"""Long, independent simulation runs in a process pool, each kept on disk as it finishes.

A run is a task (a JSON-able dict) and a function of it, `fn(task) -> dict`. Its result is saved under the
task and a hash of the code that computes it, so an interrupted panel picks up where it stopped and a
code change never reuses an old result. RL_DBS_WORKERS (default 1) sets how many run at once.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def code_hash(files: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def cache_file(folder: Path, key: dict, code: str, suffix: str = ".json") -> Path:
    """Where `key`'s result lives. A `folder` entry in the key is left out: moving the cache keeps it."""
    folder.mkdir(parents=True, exist_ok=True)
    key = {k: v for k, v in key.items() if k != "folder"}
    return folder / (hashlib.sha256(json.dumps([key, code], sort_keys=True).encode()).hexdigest()[:20] + suffix)


def _run(fn: Callable[[dict], dict], task: dict, folder: Path, code: str) -> dict:
    out = fn(task)
    f = cache_file(folder, task, code)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"task": task, "code": code, "result": out}))
    tmp.replace(f)
    return out


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _progress(done: int, total: int) -> None:
    """`done/total` for scruff's status, when it runs us."""
    f = os.environ.get("SCRUFF_PROGRESS")
    if f:
        Path(f).write_text(f"{done}/{total}")


def run_all(fn: Callable[[dict], dict], tasks: dict[str, list[dict]], *, folder: Path, code: str,
            size: Callable[[dict], float], before: Callable[[dict], object] | None = None,
            shared: Callable[[dict], object] = lambda task: None) -> dict[str, list[dict]]:
    """name -> the results of that name's tasks, in order. Longest first (`size`), which packs the
    pool best. `before(task)` runs once per distinct `shared(task)` ahead of everything else, for
    work several tasks share (a spin-up); it saves its own result."""
    out: dict[str, list] = {name: [None] * len(ts) for name, ts in tasks.items()}
    todo = []
    for name, ts in tasks.items():
        for i, task in enumerate(ts):
            f = cache_file(folder, task, code)
            if f.exists():
                out[name][i] = json.loads(f.read_text())["result"]
            else:
                todo.append((name, i, task))
    todo.sort(key=lambda j: -size(j[2]))
    first = list({json.dumps(shared(t)): t for _, _, t in todo}.values()) if before else []
    total = len(first) + sum(map(len, out.values()))
    done = total - len(first) - len(todo)
    _progress(done, total)
    _log(f"{total} runs and spin-ups, {total - done} to do")
    if not todo:
        return out
    with ProcessPoolExecutor(int(os.environ.get("RL_DBS_WORKERS", "1"))) as pool:
        futs = {pool.submit(before, task): None for task in first}
        for fut in as_completed(futs):
            fut.result()
            done += 1
            _progress(done, total)
        futs = {pool.submit(_run, fn, task, folder, code): (name, i) for name, i, task in todo}
        for fut in as_completed(futs):
            name, i = futs[fut]
            out[name][i] = fut.result()
            done += 1
            _progress(done, total)
            _log(f"{name} run {i} done ({done}/{total})")
    return out
