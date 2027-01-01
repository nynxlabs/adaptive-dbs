"""The pawtrace panel entries for Lindahl & Hellgren Kotaleski 2016 (`fn(config, seed) -> series`).

cells       single cells without synaptic input (Table 3); instant
conditions  named networks and their rates, synchrony, oscillation, coherence and phases, with changes
            between pairs of them and the sign tables (Fig. 2-4, 9; Tables 10, 11)
inhibition  MSN rates against cortical drive with one source of inhibition at a time (Fig. 5A)
selection   two competing actions: which are selected, over trials (Fig. 7A, 8A)

Every run is one network from one seed. A condition's value is the mean over `networks` seeds (seed,
seed + 1, ...); one seed keeps its wiring and start in every condition that doesn't change them. Runs go
to a process pool (RL_DBS_WORKERS, default 1). Each finished one is kept under runs/lindahl2016-cache/,
keyed by its settings and the code, so a stopped panel picks up where it was and panels share runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_PLANT = "plants/parkinsons/lindahl2016/"
CODE = tuple(_PLANT + f for f in ("params.py", "model.py", "analysis.py")) + ("adapters/lindahl2016_panels.py",)
PAIRS = (("TI", "TI"), ("TI", "TA"), ("TA", "TA"), ("STN", "STN"), ("STN", "TI"), ("STN", "TA"), ("GPe", "GPe"), ("STN", "GPe"))


# ---------------------------------------------------------------- one run


def _network(task: dict):
    from plants.parkinsons.lindahl2016 import Network, NetworkParams, Numerics

    net = {k: tuple(v) if isinstance(v, list) else v for k, v in task.get("network", {}).items()}
    return Network(NetworkParams(**net), Numerics(**task.get("numerics") or {}), task["network_seed"])


def _rest(task: dict) -> dict:
    """Unperturbed activity over `record_s` seconds, after `settle_s` that are dropped."""
    from plants.parkinsons.lindahl2016 import analysis as an
    from plants.parkinsons.lindahl2016.params import POPS

    net = _network(task)
    state = net.params.state
    t0 = 1000.0 * task["settle_s"]
    t1 = t0 + 1000.0 * task["record_s"]
    net.advance(t0)
    t, i = net.advance(t1 - t0)
    rng = np.random.default_rng([task["network_seed"], 7])       # which cells and pairs are measured
    out, sample, cells = {}, task.get("cells", 300), {}
    for k, p in enumerate(POPS):
        lo, hi = net.off[k], net.off[k + 1]
        mine = (i >= lo) & (i < hi)
        out[f"rate.{p}"] = float(mine.sum() / (hi - lo) / task["record_s"])
        out[f"fano.{p}"] = an.fano(an.population(t[mine], t0, t1))
        some = np.sort(rng.permutation(np.arange(lo, hi))[:sample])
        out[f"oi.{p}"] = an.oscillation_index(an.trains(t[mine], i[mine], some, t0, t1))
        cells[p] = np.arange(lo, hi)
    cells["GPe"] = np.concatenate([cells["TA"], cells["TI"]])
    for p in ("TA", "TI", "GPe", "STN"):
        out[f"cv.{p}"] = an.cv_isi(t, i, cells[p])
    if task.get("pairs"):
        # cells that fire at least once every 2 s: a silent train has no coherence or phase
        n_spikes = np.bincount(i, minlength=net.off[-1])
        on = {p: c[n_spikes[c] >= task["record_s"] / 2] for p, c in cells.items()}
        everyone = np.concatenate([on["GPe"], on["STN"]])
        row = np.full(net.off[-1], -1)
        row[everyone] = np.arange(len(everyone))
        if len(everyone):
            x = an.trains(t, i, everyone, t0, t1)
            phase = an.phases(x, an.PHASE_BANDS[state])
        for a, b in PAIRS:
            pa, pb = an.pairs(rng, on[a], on[b], task["pairs"])
            name = f"{a}-{b}"
            if not len(pa):
                out |= {f"{m}.{name}": float("nan") for m in ("coh/sig", "cos", "phase", "lock")}
                continue
            c, sig = an.coherence(x[row[pa]], x[row[pb]], an.PEAK_HZ[state], an.WINDOW[state])
            angle, length = an.phase_relation(phase[row[pa]], phase[row[pb]])
            out |= {f"coh/sig.{name}": c / sig, f"cos.{name}": float(np.cos(angle)), f"phase.{name}": angle, f"lock.{name}": length}
    return out


def _selection(task: dict) -> dict:
    """SNr rates of the two action pools in the 100 ms of each burst. Trials cycle through the input
    pairs (strong, weak); odd trials swap which action gets the strong input."""
    from plants.parkinsons.lindahl2016.params import POPS

    net = _network(task)
    net.advance(1000.0 * task["settle_s"])
    lo, hi = net.off[POPS.index("SNr")], net.off[POPS.index("SNr") + 1]
    pools = {(p, a): net.pool(p, a, task["share"]) for p in ("D1", "D2") for a in (0, 1)}
    size = np.array([len(range(a, hi - lo, 2)) for a in (0, 1)])
    d2 = net.params.channels == "D1+D2"
    rows, rest = [], []
    for trial in range(task["trials"]):
        for strong, weak in task["pairs_of_inputs"]:
            level = (strong, weak) if trial % 2 == 0 else (weak, strong)
            bursts = [("D1", pools["D1", a], level[a]) for a in (0, 1)]
            if d2:      # state 1 drives action 1's Go cells and action 2's NoGo cells, and vice versa
                bursts += [("D2", pools["D2", 1 - a], level[a]) for a in (0, 1)]
            _, i = net.advance(100.0, bursts=bursts)
            mine = i[(i >= lo) & (i < hi)] - lo
            hz = np.bincount(mine % 2, minlength=2) / size / 0.1
            rows.append([float(v) for v in (hz if trial % 2 == 0 else hz[::-1])])       # strong action first
            t, i = net.advance(900.0)
            late = (t > t[-1] - 500.0) & (i >= lo) & (i < hi) if len(t) else np.zeros(0, bool)
            rest.append(float(late.sum() / (hi - lo) / 0.5))
    return {"snr_hz": rows, "rest.rate.SNr": float(np.mean(rest))}


def simulate(task: dict) -> dict:
    return (_selection if task.get("kind") == "selection" else _rest)(task)


# ---------------------------------------------------------------- many runs


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _code_hash() -> str:
    h = hashlib.sha256()
    for f in CODE:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def _cache_dir() -> Path:
    return Path(os.environ.get("LINDAHL_CACHE", ROOT / "runs/lindahl2016-cache"))


def _use_cache_dir(path: str) -> None:
    os.environ["LINDAHL_CACHE"] = path


def _cache_file(task: dict, code: str) -> Path:
    return _cache_dir() / f"{hashlib.sha256(json.dumps([task, code], sort_keys=True).encode()).hexdigest()[:20]}.json"


def _run_task(task: dict, code: str) -> dict:
    out = simulate(task)
    f = _cache_file(task, code)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"task": task, "code": code, "result": out}))
    tmp.replace(f)
    return out


def _progress(done: int, total: int) -> None:
    f = os.environ.get("SCRUFF_PROGRESS")       # for scruff's status, when it runs us
    if f:
        Path(f).write_text(f"{done}/{total}")


def run_tasks(tasks: list[dict]) -> list[dict]:
    """One result per task, in order; equal tasks run once."""
    code = _code_hash()
    files = [_cache_file(t, code) for t in tasks]
    todo = {f: t for f, t in zip(files, tasks) if not f.exists()}
    workers = int(os.environ.get("RL_DBS_WORKERS", "1"))
    _log(f"{len(tasks)} runs asked for, {len(todo)} to do, {workers} at a time")
    if workers <= 1:
        for k, t in enumerate(todo.values()):
            _progress(k, len(todo))
            _run_task(t, code)
    elif todo:
        with ProcessPoolExecutor(workers, initializer=_use_cache_dir, initargs=(str(_cache_dir()),)) as pool:
            for k, fut in enumerate(as_completed([pool.submit(_run_task, t, code) for t in todo.values()])):
                fut.result()
                _progress(k + 1, len(todo))
    return [json.loads(f.read_text())["result"] for f in files]


def _tasks(config: dict, seed: int, cond: dict, keys: tuple[str, ...]) -> list[dict]:
    """`cond` in each network seed. `base` holds network settings shared by the panel."""
    own = {k: v for k, v in cond.items() if k not in ("name", "network")}
    task = {**{k: config[k] for k in keys if k in config}, **own, "network": {**config.get("base", {}), **cond.get("network", {})}}
    return [{**task, "network_seed": seed + n} for n in range(int(config.get("networks", 1)))]


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


# ---------------------------------------------------------------- panels


def cells(config: dict, seed: int) -> dict:
    """Rate of one mean cell of each kind with its injected current I_e and no synaptic input, started above
    threshold (what the gates read) and, for the record, from rest."""
    from plants.parkinsons.lindahl2016.model import isolated_cell_rate

    dt = config.get("dt_ms", 0.1)
    pops = ("TA", "TI", "SNr", "STN", "FSN", "D1", "D2")
    return {"features": _table({f"rate.{p}": isolated_cell_rate(p, dt=dt) for p in pops}
                               | {f"from_rest.rate.{p}": isolated_cell_rate(p, dt=dt, start="rest") for p in pops})}


REST_KEYS = ("settle_s", "record_s", "cells", "pairs", "numerics")


def _means(rs: list[dict]) -> dict:
    out = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
    for k in [k for k in out if k.startswith("phase.")]:                # an angle has no plain mean
        z = np.mean([r[k.replace("phase", "lock")] * np.exp(1j * r[k]) for r in rs])
        out[k], out[k.replace("phase", "cos")] = float(np.angle(z)), float(np.cos(np.angle(z)))
    return out


def conditions(config: dict, seed: int) -> dict:
    """Every measure of every condition; b/a for `compare: [[a, b], ...]`; the agreement with
    `signs: {condition: {population: "sync/osc"}}`, changes from `signs_from`, with + as more and with + as less."""
    from plants.parkinsons.lindahl2016.params import POPS

    conds = config["conditions"]
    lists = [_tasks(config, seed, c, REST_KEYS) for c in conds]
    flat = iter(run_tasks([t for ts in lists for t in ts]))
    res = {c["name"]: _means([next(flat) for _ in ts]) for c, ts in zip(conds, lists)}
    f = {f"{n}.{k}": v for n, r in res.items() for k, v in r.items()}
    for n, r in res.items():
        coh = [v for k, v in r.items() if k.startswith("coh/sig.")]
        if coh:
            f[f"{n}.coh/sig.max"], f[f"{n}.coh/sig.min"] = float(np.max(coh)), float(np.min(coh))
        f[f"{n}.TI/TA.rate"] = r["rate.TI"] / r["rate.TA"] if r["rate.TA"] else float("nan")
        f[f"{n}.TI/TA.cv"] = r["cv.TI"] / r["cv.TA"]
    for a, b in config.get("compare", []):
        for k in res[a]:
            if k.split(".")[0] in ("rate", "fano", "oi", "cv", "lock"):
                f[f"{b}/{a}.{k}"] = res[b][k] / res[a][k] if res[a][k] else float("nan")
        for m in ("fano", "oi"):
            f[f"{b}/{a}.{m}.raised"] = float(sum(res[b][f"{m}.{p}"] > res[a][f"{m}.{p}"] for p in POPS))
    if "signs" in config:
        hits: dict[str, list] = {"fano": [], "oi": []}      # +1 the change is up where the sign is + (or down at -), -1 the other way
        lost = {"fano": 0, "oi": 0}                         # signs that can't be scored: a silent population has no synchrony
        for name, row in config["signs"].items():
            for p, s in row.items():
                for m, want in zip(("fano", "oi"), s.split("/")):
                    if want == "0":
                        continue
                    change = res[name][f"{m}.{p}"] - res[config["signs_from"]][f"{m}.{p}"]
                    if np.isfinite(change):
                        hits[m].append(np.sign(change) * (1 if want == "+" else -1))
                    else:
                        lost[m] += 1
        for m, h in hits.items():
            h = np.array(h)
            f[f"signs.{m}.printed"], f[f"signs.{m}.scored"], f[f"signs.{m}.unscorable"] = len(h) + lost[m], len(h), lost[m]
            f[f"signs.{m}.plus_is_more"] = float(np.mean(h > 0)) if len(h) else float("nan")
            f[f"signs.{m}.plus_is_less"] = float(np.mean(h < 0)) if len(h) else float("nan")
    return {"features": _table(f)}


SOURCES = {"MSN": ("D1-D1", "D1-D2", "D2-D1", "D2-D2"), "FSN": ("FSN-D1", "FSN-D2"), "TA": ("TA-D1", "TA-D2")}


def inhibition(config: dict, seed: int) -> dict:
    """MSN rates with every source of striatal inhibition, one source, or none. A source's effect is
    the rate without any inhibition minus the rate with that source alone."""
    levels = [float(v) for v in config["levels"]]
    conds = []
    for name, keep in {"all": tuple(SOURCES), "none": (), **{s: (s,) for s in SOURCES}}.items():
        cut = {q: 0.0 for s, qs in SOURCES.items() if s not in keep for q in qs}
        conds += [{"name": f"{name}@{v:g}", "network": {"g_scale": cut, "ext_factor": {p: v for p in ("D1", "D2", "FSN", "STN")}}}
                  for v in levels]
    out = conditions({**config, "conditions": conds, "compare": []}, seed)
    r = dict(zip(out["features"]["x"], out["features"]["y"]))
    f, curves = {}, {}
    for p in ("D1", "D2"):
        effect = {s: np.array([r[f"none@{v:g}.rate.{p}"] - r[f"{s}@{v:g}.rate.{p}"] for v in levels]) for s in SOURCES}
        feed = np.maximum(effect["FSN"], effect["TA"])
        for tag, k in (("low", 0), ("high", -1)):
            f[f"{p}.{tag}.MSN-FSN"] = effect["MSN"][k] - effect["FSN"][k]
            f[f"{p}.{tag}.MSN-TA"] = effect["MSN"][k] - effect["TA"][k]
        share = effect["MSN"] / (effect["MSN"] + feed)
        f[f"{p}.share_rise"] = share[-1] - share[0]
        for name in ("all", "none", *SOURCES):
            curves[f"{p}_{name}"] = {"x": levels, "y": [r[f"{name}@{v:g}.rate.{p}"] for v in levels], "kind": "curve"}
    return {"features": _table({**r, **f}), **curves}


SELECTION_KEYS = ("settle_s", "share", "trials", "numerics")


def selection(config: dict, seed: int) -> dict:
    """Outcomes per condition. An action is selected if its SNr pool's rate in the burst is below
    half the control network's mean SNr rate, which a separate run without bursts gives."""
    levels = [float(v) for v in config["levels"]]
    grid = [[a, b] for a in levels for b in levels if a >= b]
    conds = config["conditions"]
    lists = [_tasks(config, seed, {**c, "kind": "selection", "pairs_of_inputs": grid}, SELECTION_KEYS) for c in conds]
    ref = _tasks({**config, "record_s": config["reference_s"]}, seed, {"network": config["reference"]}, REST_KEYS)
    done = iter(run_tasks([*ref, *(t for ts in lists for t in ts)]))
    base = [next(done)["rate.SNr"] for _ in ref]
    f, out = {"reference.rate.SNr": float(np.mean(base))}, {}
    unequal = np.array([a > b for a, b in grid])
    for c, ts in zip(conds, lists):
        share, rest = np.zeros((len(grid), 4)), []
        for b in base:
            r = next(done)
            on = np.array(r["snr_hz"]).reshape(-1, len(grid), 2) < 0.5 * b
            rest.append(r["rest.rate.SNr"])
            for k, o in enumerate((on[..., 0] & ~on[..., 1], on[..., 1] & ~on[..., 0], on.all(-1), ~on.any(-1))):
                share[:, k] += o.mean(axis=0) / len(base)
        n = c["name"]
        f[f"{n}.strong_only"] = float(share[unequal, 0].mean())         # the stronger input wins alone
        f[f"{n}.weak_only"] = float(share[unequal, 1].mean())
        f[f"{n}.dual"], f[f"{n}.none"] = float(share[:, 2].mean()), float(share[:, 3].mean())
        f[f"{n}.dual_top"] = float(share[grid.index([levels[-1], levels[-1]]), 2])
        f[f"{n}.rest.rate.SNr"] = float(np.mean(rest))
        for k, name in enumerate(("strong", "weak", "dual", "none")):
            out[f"{n}_{name}"] = {"x": [f"{a:g},{b:g}" for a, b in grid], "y": share[:, k].tolist(), "kind": "table"}
    for a, b in config.get("compare", []):
        for k in ("strong_only", "dual", "dual_top", "none", "rest.rate.SNr"):
            f[f"{b}-{a}.{k}"] = f[f"{b}.{k}"] - f[f"{a}.{k}"]
    return {"features": _table(f), **out}
