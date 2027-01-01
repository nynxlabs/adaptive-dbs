"""pawtrace panel entries for Popovych & Tass 2019 (`fn(config, seed) -> series`).

pop-nostim      the network without stimulation: order parameter and LFP period (§ Methods, Fig. 1)
pop-adbs        aDBS at the three settings the text prints values for (Fig. 4A-C)
pop-apldf       apLDF at the three settings the text prints values for (Fig. 6A-C)
pop-cdbs        cDBS at GW = 2 ms, K = 1 and 2 (values printed with Fig. 8D)
pop-efficiency  amount of stimulation at a given desynchronization, from sweeps over K (Fig. 8C, D)
pop-bursts      LFP burst lengths (Fig. 9E-G and 10)

Only pop-nostim has been run. The others, which stimulate, are written and tested on short runs.

Every condition is a set of independent runs, `networks` x `ramps`: `networks` draws of the cells
(the wave-free ones `networks_file` lists, else seeds seed, seed + 1, ...), each with `ramps` ramp
times spread evenly over [0, 2000] ms. `networks_file` is the name of a list kept beside the
circuit, plants/parkinsons/popovych2019/wave-free-networks.json for the paper's own coupling. A
condition's value is the mean over its runs of each run's time average. Runs are independent, so they go to a process pool (RL_DBS_WORKERS, default 1) and
each finished one is kept under runs/popovych2019-cache/, keyed by its settings and by the code
that computes it: an interrupted panel picks up where it stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LISTS = ROOT / "plants/parkinsons/popovych2019"       # where the wave-free lists are kept
CODE = ("plants/parkinsons/popovych2019/params.py", "plants/parkinsons/popovych2019/model.py",
        "plants/parkinsons/popovych2019/controlled.py", "plants/parkinsons/popovych2019/analysis.py",
        "controllers/parkinsons/popovych2019/delayed_feedback.py", "adapters/popovych2019_panels.py",
        "adapters/interface.py", "adapters/pairing.py")
RUN_KEYS = ("t_stim_s", "t_from_s", "t_end_s", "min_silence_ms", "other_silences_ms", "ramp_at", "network", "spinup_s")
F_HZ = 130.0


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- one run


def _plant_config(task: dict):
    from plants.parkinsons.popovych2019 import NetworkParams, PlantConfig, PulseShape

    return PlantConfig(network=NetworkParams(**task.get("network") or {}), spinup_s=task["spinup_s"],
                       pulse=PulseShape(gap_ms=task["condition"].get("gap_ms", 0.0)))


def _spun_up(task: dict) -> dict[str, np.ndarray]:
    """The network after its spin-up, shared by every run of that network (kept on disk, since each
    run is its own task): its state `y`, `f`, and the spin-up's STN spikes `t` (ms, up to 0), `c`."""
    from plants.parkinsons.popovych2019.controlled import spin_up

    keys = {k: task.get(k) for k in ("network", "network_seed", "spinup_s")}
    f = _cache_file({"spinup": keys}, _code_hash(CODE[:3])).with_suffix(".npz")
    if not f.exists():
        cfg, sp = _plant_config(task), []
        y, u = spin_up(cfg, task["network_seed"], sp)
        t, c = (np.concatenate(a) for a in zip(*sp))
        stn = c < cfg.network.n
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, y=y, f=u, t=t[stn] - cfg.spinup_s * 1000.0, c=c[stn])
        tmp.replace(f)
    with np.load(f) as d:
        return {k: d[k] for k in d.files}


def _whole_course(task: dict, n: int, spun: dict | None, t: np.ndarray, c: np.ndarray, bin_s: float = 0.25) -> dict:
    """R over an unstimulated run from the fresh start, spin-up included: means over `bin_s`, None
    where under 95% of the cells have a phase. The time axis is the paper's: 0 is the spin-up's end.
    The STN spikes themselves are kept beside the cache, so another reading needs no new run."""
    from plants.parkinsons.popovych2019 import analysis as an

    stn = c < n
    t, c = t[stn], c[stn]
    if spun is not None:
        t, c = np.concatenate([spun["t"], t]), np.concatenate([spun["c"], c])
    f = _cache_file(task, _code_hash()).with_suffix(".spikes.npz")
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, t_ms=t, cell=c)
    k = round(bin_s * 100)
    bins = round((task["spinup_s"] + task["t_end_s"]) / bin_s)
    grid = -task["spinup_s"] * 1000.0 + 10.0 * np.arange(bins * k)
    r, m = an.order_parameter(an.burst_onsets(t, c, n, task["min_silence_ms"]), grid)
    r = np.where(m >= 0.95 * n, r, np.nan).reshape(bins, k).mean(axis=1)
    mid = -task["spinup_s"] + bin_s * (np.arange(bins) + 0.5)
    return {"t_s": mid.tolist(), "R": [None if np.isnan(v) else float(v) for v in r]}


def simulate(task: dict) -> dict:
    """One closed- or open-loop run, reduced to the paper's measures over [t_from_s, t_end_s]."""
    from adapters.interface import SignalNeed
    from adapters.pairing import Adapter
    from controllers.parkinsons.popovych2019 import PulsatileFeedback
    from plants.parkinsons.popovych2019 import Popovych2019Plant
    from plants.parkinsons.popovych2019 import analysis as an
    from plants.parkinsons.popovych2019.controlled import LFP, X

    cond = task["condition"]
    cfg, seed = _plant_config(task), task["network_seed"]
    net = cfg.network
    spun = _spun_up(task) if cfg.spinup_s else None
    plant = Popovych2019Plant(cfg, seed=seed, spun_up={seed: (spun["y"], spun["f"])} if spun else None)
    rate = plant.capabilities.signal(X).rate_hz
    ctl = PulsatileFeedback(
        SignalNeed(X, "1", rate), cond["K"], signal=cond["signal"], control_period_s=1.0 / F_HZ,
        ramp_s=task["ramp_ms"] / 1000.0, ramp_at=task["ramp_at"], t_start_s=task["t_stim_s"],
        tau_s=cond["tau_ms"] / 1000.0 if cond["signal"] == "ldf" else None,
        thresholds=tuple(cond["thresholds"]) if cond.get("thresholds") else None)
    periods = int(round(task["t_end_s"] * F_HZ))
    trace = Adapter(ctl, plant).run(periods / F_HZ, seed=seed)

    a, b = task["t_from_s"], task["t_end_s"]
    t, c = plant.spikes()
    grid = np.arange(a * 1000.0, b * 1000.0, 10.0)

    def order(min_silence_ms: float) -> tuple[np.ndarray, float]:
        """R(t) where at least 95% of the cells have a phase (from the first to the last such
        point: near the end some cells have had their last burst), and the share of such points."""
        r, m = an.order_parameter(an.burst_onsets(t, c, net.n, min_silence_ms), grid)
        good = np.flatnonzero(m >= 0.95 * net.n)
        return (r[good[0]:good[-1] + 1] if len(good) else np.full(1, np.nan)), len(good) / len(grid)

    r_use, coverage = order(task["min_silence_ms"])
    log = np.array([(s, on, amt) for s, on, amt in ctl.log if s >= a - 1e-9], dtype=float)
    x = trace.signal(X)[int(round(a * rate)):]
    turns = an.ring_turns(an.burst_onsets(t, c, net.n, task["min_silence_ms"]), np.arange(a, b) * 1000.0)
    turns = turns[~np.isnan(turns)]
    late = (t >= a * 1000) & (c < net.n)
    course = {"course": _whole_course(task, net.n, spun, t, c)} if cond["K"] == 0 else {}
    return {
        **course,
        "R": float(r_use.mean()),
        "R_sd": float(r_use.std()),
        "phase_coverage": coverage,
        # share of the window's whole seconds with a wave round the ring (where every cell has a phase)
        "wave_share": float((turns != 0).mean()) if len(turns) else float("nan"),
        # the same run read with other burst criteria (30 ms of silence is our choice)
        "R_other_silences": {f"{q:g}": float(order(q)[0].mean()) for q in task.get("other_silences_ms", [])},
        "Ton": float(log[:, 1].mean()),
        "amount": float(log[:, 2].mean()),
        "period_ms": an.lfp_period_ms(trace.signal(LFP)[int(round(a * rate)):], 1000.0 / rate),
        "x_max": float(x.max()),
        "stn_rate_hz": float(late.sum() / net.n / (b - a)),
        "burst_lengths_s": [float(v) for v in an.lfp_burst_lengths(r_use)] if len(r_use) > 100 else [],
    }


# ---------------------------------------------------------------- many runs


def _code_hash(files: tuple[str, ...] = CODE) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def _cache_dir() -> Path:
    return Path(os.environ.get("POPOVYCH_CACHE", ROOT / "runs/popovych2019-cache"))


def _use_cache_dir(path: str) -> None:
    os.environ["POPOVYCH_CACHE"] = path


def _cache_file(task: dict, code: str) -> Path:
    key = hashlib.sha256(json.dumps([task, code], sort_keys=True).encode()).hexdigest()[:20]
    return _cache_dir() / f"{key}.json"


def _run_task(task: dict, code: str) -> dict:
    out = simulate(task)
    f = _cache_file(task, code)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"task": task, "code": code, "result": out}))
    tmp.replace(f)
    return out


RULE = ("no turn round the ring at every whole second from 60 to 10 s before the spin-up's end, "
        "with a phase for every STN cell")


def wave_free(spun: dict, n: int, min_silence_ms: float) -> tuple[bool, list]:
    """Our selection rule (RULE): no turn round the ring at every whole second from 60 to
    10 s before the spin-up's end, with a phase for every cell. Also returns the turns (None: no
    phase). It never looks at R."""
    from plants.parkinsons.popovych2019 import analysis as an

    w = an.ring_turns(an.burst_onsets(spun["t"], spun["c"], n, min_silence_ms), np.arange(-60, -9) * 1000.0)
    return bool((w == 0).all()), [None if np.isnan(v) else int(v) for v in w]


def _candidate(task: dict) -> tuple[bool, list]:
    return wave_free(_spun_up(task), _plant_config(task).network.n, task["min_silence_ms"])


def write_list(out: Path, head: dict, candidates: dict[str, dict]) -> None:
    """The list as JSON, one line per setting and per candidate."""
    rows = [f" {json.dumps(k)}: {json.dumps(v)}" for k, v in head.items()]
    rows.append(' "candidates": {\n' + ",\n".join(f'  "{s}": {json.dumps(c)}' for s, c in candidates.items()) + "\n }")
    out.write_text("{\n" + ",\n".join(rows) + "\n}\n")


def select_networks(out: Path, first: int, tries: int, need: int, spinup_s: float, min_silence_ms: float,
                    network: dict | None = None) -> bool:
    """Try network seeds first, first + 1, ... and keep the first `need` wave-free ones, in seed
    order. `network` changes the network's parameters (another coupling needs its own choice: a seed
    that is wave-free in one may not be in another). Writes every candidate's turns, and whether it was
    kept, to `out`; an existing file is never redone."""
    if out.exists():
        raise SystemExit(f"{out} exists: the networks are chosen once")
    tasks = {s: {"network_seed": s, "spinup_s": spinup_s, "min_silence_ms": min_silence_ms, "condition": {},
                 **({"network": network} if network else {})}
             for s in range(first, first + tries)}
    got: dict[int, tuple[bool, list]] = {}

    def settled() -> tuple[list[int], int]:
        """Accepted seeds and candidates judged, over the unbroken run of finished seeds."""
        ok, judged = [], 0
        for s in tasks:
            if s not in got or len(ok) == need:
                break
            judged += 1
            if got[s][0]:
                ok.append(s)
        return ok, judged

    _progress(0, tries)
    left = list(tasks)
    workers = int(os.environ.get("RL_DBS_WORKERS", "1"))
    with ProcessPoolExecutor(workers, initializer=_use_cache_dir, initargs=(str(_cache_dir()),)) as pool:
        running = {}
        while True:
            while left and len(running) < workers and len(settled()[0]) < need:
                s = left.pop(0)
                running[pool.submit(_candidate, tasks[s])] = s
            if not running:
                break
            for fut in wait(running, return_when=FIRST_COMPLETED).done:
                s = running.pop(fut)
                got[s] = fut.result()
                _progress(len(got), tries)
                _log(f"network {s}: {'wave-free' if got[s][0] else 'rejected'}")
    ok, judged = settled()
    head = {
        "rule": RULE, "first_candidate": first, "max_candidates": tries, "needed": need,
        "spinup_s": spinup_s, "min_silence_ms": min_silence_ms, "network": network, "complete": len(ok) == need,
        "chosen": ok, "judged": judged, "rejected": judged - len(ok)}
    # seeds after the last one judged were already running side by side: listed, not counted
    write_list(out, head, {str(s): {"judged": s < first + judged, "wave_free": got[s][0], "turns": got[s][1]}
                           for s in sorted(got)})
    return len(ok) == need


def network_seeds(config: dict, seed: int) -> list[int]:
    """The chosen wave-free networks if the config names their list, else seed, seed + 1, ... Only
    the list's file name counts: lists are kept in LISTS."""
    name, n = config.get("networks_file"), int(config["networks"])
    if not name:
        return [seed + i for i in range(n)]
    d = json.loads((LISTS / Path(name).name).read_text())
    same = all(d[k] == config[k] for k in ("spinup_s", "min_silence_ms")) \
        and d["network"] == (config.get("network") or None)
    if not d["complete"] or len(d["chosen"]) != n or d["first_candidate"] != seed or not same:
        raise ValueError(f"{name} doesn't fit this panel: seed {seed}, {n} networks")
    return d["chosen"]


def tasks_for(config: dict, seed: int, cond: dict) -> list[dict]:
    ramps = np.linspace(0.0, 2000.0, int(config["ramps"])) if int(config["ramps"]) > 1 else [1000.0]
    if cond["K"] == 0:
        ramps = ramps[:1]            # nothing is ramped: more ramp times would be the same run
    keys = {k: config[k] for k in RUN_KEYS if k in config}
    return [{**keys, "condition": {k: v for k, v in cond.items() if k != "name"}, "network_seed": s,
             "ramp_ms": float(rm)} for s in network_seeds(config, seed) for rm in ramps]


def _progress(done: int, total: int) -> None:
    """`done/total` for scruff's status, when it runs us."""
    f = os.environ.get("SCRUFF_PROGRESS")
    if f:
        Path(f).write_text(f"{done}/{total}")


def run_conditions(config: dict, seed: int, conditions: list[dict]) -> dict[str, list[dict]]:
    """name -> the results of that condition's runs."""
    code = _code_hash()
    out: dict[str, list] = {}
    todo = []
    for cond in conditions:
        tasks = tasks_for(config, seed, cond)
        out[cond["name"]] = [None] * len(tasks)
        for i, task in enumerate(tasks):
            f = _cache_file(task, code)
            if f.exists():
                out[cond["name"]][i] = json.loads(f.read_text())["result"]
            else:
                todo.append((cond["name"], i, task))
    _log(f"{sum(map(len, out.values()))} runs, {len(todo)} to do")
    workers = int(os.environ.get("RL_DBS_WORKERS", "1"))
    first = list({(t["network_seed"], json.dumps(t.get("network")), t["spinup_s"]): t for _, _, t in todo
                  if t["spinup_s"]}.values())       # one spin-up per network, before the runs need it
    total = len(first) + sum(map(len, out.values()))       # spin-ups and runs
    done = total - len(first) - len(todo)
    _progress(done, total)
    if workers <= 1:
        for task in first:
            _spun_up(task)
            done += 1
            _progress(done, total)
        for name, i, task in todo:
            out[name][i] = _run_task(task, code)
            done += 1
            _progress(done, total)
            _log(f"{name} run {i} done")
    else:
        # the folder is handed over: workers may come from a server process with an older environment
        with ProcessPoolExecutor(workers, initializer=_use_cache_dir, initargs=(str(_cache_dir()),)) as pool:
            for fut in as_completed([pool.submit(_spun_up, task) for task in first]):
                fut.result()
                done += 1
                _progress(done, total)
                _log("spin-up done")
            futs = {pool.submit(_run_task, task, code): (name, i) for name, i, task in todo}
            for fut in as_completed(futs):
                name, i = futs[fut]
                out[name][i] = fut.result()
                done += 1
                _progress(done, total)
                _log(f"{name} run {i} done")
    return out


# ---------------------------------------------------------------- panels


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


def _mean(rs: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in rs]))       # a run without a value makes the mean nan


def _summary(res: dict[str, list[dict]]) -> dict:
    f = {}
    for name, rs in res.items():
        for key in ("R", "Ton", "amount", "period_ms", "x_max", "stn_rate_hz", "phase_coverage", "wave_share"):
            f[f"{name}.{key}"] = _mean(rs, key)
        for q in rs[0].get("R_other_silences", {}):
            f[f"{name}.R_silence{q}"] = float(np.mean([r["R_other_silences"][q] for r in rs]))
        for key in ("R", "Ton"):
            f[f"{name}.{key}_run_sd"] = float(np.std([r[key] for r in rs], ddof=1)) if len(rs) > 1 else float("nan")
    return f


def conditions(config: dict, seed: int) -> dict:
    """Runs the conditions the panel's config lists and tabulates each one's measures; unstimulated
    ones also give R over the whole run and its mean per 50 s."""
    res = run_conditions(config, seed, config["conditions"])
    feats, curves = _summary(res), {}
    for name, rs in res.items():
        for i, r in enumerate(rs):
            if "course" not in r:
                continue
            t = np.array(r["course"]["t_s"])
            v = np.array([np.nan if q is None else q for q in r["course"]["R"]])
            ok = ~np.isnan(v)
            curves[f"R_over_time_{name}_net{i}"] = {"x": t[ok].tolist(), "y": v[ok].tolist(), "kind": "curve"}
            for lo in np.arange(-config["spinup_s"], config["t_end_s"], 50.0):       # is it still climbing?
                w = ok & (t >= lo) & (t < lo + 50.0)
                feats[f"{name}.net{i}.R_from_{lo:g}s"] = float(v[w].mean()) if w.any() else float("nan")
    return {"features": _table(feats), **curves}


def amount_at(r: np.ndarray, amount: np.ndarray, target: float) -> float:
    """The smallest amount at which the sweep's (R, amount) line, joined in order of K, reaches
    R = target; nan if it never does ("the smallest amount of the stimulation", § Results)."""
    best = float("nan")
    for r0, r1, a0, a1 in zip(r[:-1], r[1:], amount[:-1], amount[1:]):
        if min(r0, r1) <= target <= max(r0, r1) and r0 != r1:
            a = a0 + (a1 - a0) * (target - r0) / (r1 - r0)
            best = a if np.isnan(best) else min(best, a)
    return best


def efficiency(config: dict, seed: int) -> dict:
    """Sweeps over K; the amount of stimulation where each one crosses the printed R levels."""
    conds = [{**{k: v for k, v in sw.items() if k != "K"}, "K": K, "name": f"{sw['name']}@{K:g}"}
             for sw in config["sweeps"] for K in sw["K"]]
    res = run_conditions(config, seed, conds)
    feats, out = _summary(res), {}
    for sw in config["sweeps"]:
        r = np.array([_mean(res[f"{sw['name']}@{K:g}"], "R") for K in sw["K"]])
        a = np.array([_mean(res[f"{sw['name']}@{K:g}"], "amount") for K in sw["K"]])
        if np.isnan(r).any():       # a crossing beside such a point can be missed
            _log(f"{sw['name']}: no R at K = {[K for K, v in zip(sw['K'], r) if np.isnan(v)]}, left out of its crossings")
        for level in config["levels"]:
            feats[f"{sw['name']}.amount_at_{level:g}"] = amount_at(r, a, level)
        out[f"R_{sw['name']}"] = {"x": [float(k) for k in sw["K"]], "y": r.tolist(), "kind": "curve"}
        out[f"amount_{sw['name']}"] = {"x": [float(k) for k in sw["K"]], "y": a.tolist(), "kind": "curve"}
    return {"features": _table(feats), **out}


def bursts(config: dict, seed: int) -> dict:
    """LFP burst lengths, pooled over each condition's runs."""
    from scipy.stats import ranksums

    res = run_conditions(config, seed, config["conditions"])
    feats = _summary(res)
    pooled = {n: np.concatenate([r["burst_lengths_s"] for r in rs]) for n, rs in res.items()}
    for n, L in pooled.items():
        feats[f"{n}.bursts"] = len(L)
        feats[f"{n}.under_5s"] = float((L < 5.0).mean()) if len(L) else float("nan")
        feats[f"{n}.mean_s"] = float(L.mean()) if len(L) else float("nan")
        feats[f"{n}.median_s"] = float(np.median(L)) if len(L) else float("nan")
    for a, b in config.get("compare", []):
        ok = len(pooled[a]) and len(pooled[b])
        feats[f"p.{a}.{b}"] = float(ranksums(pooled[a], pooled[b]).pvalue) if ok else float("nan")
        feats[f"mean_diff.{a}.{b}"] = feats[f"{a}.mean_s"] - feats[f"{b}.mean_s"]
    return {"features": _table(feats)}


def main() -> None:
    p = argparse.ArgumentParser(description="Choose the wave-free networks (once, before any scored run).")
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--tries", type=int, required=True)
    p.add_argument("--need", type=int, required=True)
    p.add_argument("--spinup-s", type=float, required=True)
    p.add_argument("--min-silence-ms", type=float, required=True)
    p.add_argument("--network", type=json.loads, default=None,
                   help="network settings that differ from the paper's, as JSON, such as '{\"g_gs\": 1.34}'")
    a = p.parse_args()
    raise SystemExit(0 if select_networks(a.out, a.first, a.tries, a.need, a.spinup_s, a.min_silence_ms, a.network) else 3)


if __name__ == "__main__":
    main()
