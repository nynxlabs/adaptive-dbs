"""pawtrace panel entries for Ahmadipour et al. 2026 (`fn(config, seed) -> series`).

conditions  named conditions and their measures; changes between pairs of them (Fig. 2, 3D)
sweeps      measures against the stimulated fraction, and where each comes back to the healthy level
            (Fig. 1B, 1C, 1E, 3A, 3D, 4A, S2, S3, S5, S6)
freq_map    the frequency-by-fraction map and its two boundaries (Fig. 4B)
synapses    the three plastic synapses under a 7 ms train (Fig. 5); no network, instant

`freq_map` hasn't been run yet, nor have the S2, S3, S5 and S6 sweeps; the scores of the rest are in the circuit's README.

A condition is `networks` independent realizations (network seeds seed, seed + 1, ...; the paper uses
four), each `t_end_s` long with the first `t_from_s` dropped, and its value is their mean. The same
realization keeps its start in every condition, its wiring unless its plasticity or alterations differ, and its
external input only at one dopamine level (another D2 rate shifts the draws), so healthy and
parkinsonian runs aren't matched pairs; no measure here pairs runs. Runs are independent, so
they go to a process pool (RL_DBS_WORKERS, default 1), and each finished one is kept under
runs/ahmadipour2026-cache/, keyed by its settings and the code that computes it: a stopped panel
picks up where it was, and panels share runs.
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
_PLANT = "plants/parkinsons/ahmadipour2026/"
CODE = tuple(_PLANT + f for f in ("params.py", "model.py", "controlled.py", "analysis.py")) + (
    "adapters/ahmadipour2026_panels.py", "adapters/interface.py")
RUN_KEYS = ("t_onset_s", "t_from_s", "t_end_s", "numerics", "scale")


# ---------------------------------------------------------------- one run


def simulate(task: dict) -> dict:
    """One run, reduced to the paper's measures over [t_from_s, t_end_s]."""
    from adapters.interface import StimCommand
    from plants.parkinsons.ahmadipour2026 import Ahmadipour2026Plant, NetworkParams, Numerics, PlantConfig
    from plants.parkinsons.ahmadipour2026 import analysis as an

    cond = task["condition"]
    network = NetworkParams(**{**cond.get("network", {}), "scale": task.get("scale", 1.0)})
    plant = Ahmadipour2026Plant(PlantConfig(network=network, numerics=Numerics(**task.get("numerics") or {}),
                                            pattern=cond.get("pattern", "periodic")), seed=task["network_seed"])
    fraction, onset, end = cond.get("fraction", 0.0), task["t_onset_s"], task["t_end_s"]
    if onset > 0:
        plant.step(min(onset, end), StimCommand())
    if end > onset:
        plant.step(end - onset, StimCommand(on=True, amplitude=fraction, frequency_hz=1000.0 / cond["interval_ms"]
                                            if "interval_ms" in cond else cond.get("frequency_hz")))
    size = network.sizes()
    act = {p: c[round(task["t_from_s"] * an.FS):] for p, c in plant.counts().items()}
    out = {}
    for p, x in act.items():
        out[f"rate.{p}"] = an.rate_hz(x, size[p])
        for name, band in (("beta", an.BETA), ("gamma", an.GAMMA)):
            out[f"{name}.{p}"] = an.band_power(x, size[p], band)                              # Eq. 10
            out[f"{name}_raw.{p}"] = an.band_power(x, size[p], band, corrected=False)         # Eq. 9
            out[f"{name}_norm.{p}"] = an.normalized_band_power(x, band) if x.any() else float("nan")
    for p in ("STN", "D2"):
        out[f"mean_frequency.{p}"] = an.mean_frequency(act[p]) if act[p].any() else float("nan")
    for order in (2, 4):                                   # the order of the phase filter, ours
        out[f"plv{order}"] = an.plv(act["STN"], act["D2"], order)
    out["d2_d1"] = out["rate.D2"] / out["rate.D1"] if out["rate.D1"] else float("nan")
    return out


# ---------------------------------------------------------------- many runs


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _code_hash() -> str:
    h = hashlib.sha256()
    for f in CODE:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def _cache_dir() -> Path:
    return Path(os.environ.get("AHMADIPOUR_CACHE", ROOT / "runs/ahmadipour2026-cache"))


def _use_cache_dir(path: str) -> None:
    os.environ["AHMADIPOUR_CACHE"] = path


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


def _progress(done: int, total: int) -> None:
    """`done/total` for our job queue's status, when it runs us."""
    f = os.environ.get("SCRUFF_PROGRESS")
    if f:
        Path(f).write_text(f"{done}/{total}")


def _condition(cond: dict) -> dict:
    """What the simulation depends on: no name, no network setting that is the default anyway, and
    nothing about pulses nobody gets, so equal runs share one cache entry."""
    from plants.parkinsons.ahmadipour2026 import NetworkParams

    default = NetworkParams()
    net = {k: v for k, v in cond.get("network", {}).items() if NetworkParams(**{k: v}) != default}
    c = {k: v for k, v in cond.items() if k not in ("name", "network")} if cond.get("fraction") else {}
    return {**c, **({"network": net} if net else {})}


def run_conditions(config: dict, seed: int, conditions: list[dict]) -> dict[str, list[dict]]:
    """name -> one result per network realization."""
    code = _code_hash()
    keys = {k: config[k] for k in RUN_KEYS if k in config}
    n = int(config["networks"])
    out: dict[str, list] = {c["name"]: [None] * n for c in conditions}
    if len(out) != len(conditions):
        raise ValueError("two conditions have the same name")
    todo: dict[Path, tuple[dict, list]] = {}
    for cond in conditions:
        for i in range(n):
            task = {**keys, "condition": _condition(cond), "network_seed": seed + i}
            f = _cache_file(task, code)
            if f.exists():
                out[cond["name"]][i] = json.loads(f.read_text())["result"]
            else:
                todo.setdefault(f, (task, []))[1].append((cond["name"], i))
    workers = int(os.environ.get("RL_DBS_WORKERS", "1"))
    _log(f"{len(conditions) * n} runs asked for, {len(todo)} to do, {workers} at a time")

    def keep(where, result):
        for name, i in where:
            out[name][i] = result

    if workers <= 1:
        for k, (task, where) in enumerate(todo.values()):
            _progress(k, len(todo))
            keep(where, _run_task(task, code))
    else:
        # the folder is handed over: workers may come from a server process with an older environment
        with ProcessPoolExecutor(workers, initializer=_use_cache_dir, initargs=(str(_cache_dir()),)) as pool:
            futs = {pool.submit(_run_task, task, code): where for task, where in todo.values()}
            for k, fut in enumerate(as_completed(futs)):
                keep(futs[fut], fut.result())
                _progress(k + 1, len(todo))
    return out


# ---------------------------------------------------------------- summaries


def _mean(rs: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in rs]))       # one run without a value makes the mean nan


def _sem(rs: list[dict], key: str) -> float:
    return float(np.std([r[key] for r in rs], ddof=1) / np.sqrt(len(rs))) if len(rs) > 1 else 0.0


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


def _summary(res: dict[str, list[dict]]) -> dict:
    f = {}
    for name, rs in res.items():
        for key in rs[0]:
            f[f"{name}.{key}"] = _mean(rs, key)
            f[f"{name}.{key}.sem"] = _sem(rs, key)
    return f


def conditions(config: dict, seed: int) -> dict:
    """The conditions the panel lists, and for each `compare: [a, b]` the ratio b / a of every
    measure's mean (a printed "+17.9%" is a ratio of 1.179)."""
    res = run_conditions(config, seed, config["conditions"])
    f = _summary(res)
    for a, b in config.get("compare", []):
        for key in res[a][0]:
            base = f[f"{a}.{key}"]
            f[f"{b}/{a}.{key}"] = f[f"{b}.{key}"] / base if base else float("nan")
            f[f"{b}-{a}.{key}"] = f[f"{b}.{key}"] - base
    return {"features": _table(f)}


def trend(x, y) -> float:
    """Spearman's rank correlation: +1 if y always rises with x."""
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)


def _boundary(fractions: list[float], values: list[float], ceiling: float) -> float:
    """`analysis.threshold`; a sweep that never comes down counts as one step past its last fraction,
    so that "needs more than we tested" compares as more."""
    from plants.parkinsons.ahmadipour2026.analysis import threshold
    t = threshold(fractions, values, ceiling)
    return fractions[-1] + (fractions[-1] - fractions[-2]) if np.isnan(t) else t


THRESHOLD_KEYS = ("beta.STN", "beta.D2", "plv2", "plv4")
CURVE_KEYS = ("beta.STN", "beta.D2", "plv2", "rate.STN", "mean_frequency.STN", "mean_frequency.D2", "d2_d1")


def sweeps(config: dict, seed: int) -> dict:
    """Each sweep of `fractions` (0 is that sweep's own unstimulated network) against the healthy
    reference `config["healthy"]`: the thresholds, and how each measure trends with the fraction."""
    fr = [float(v) for v in config["fractions"]]
    conds = [{**config["healthy"], "name": "healthy"}]
    for sw in config["sweeps"]:
        conds += [{**sw, "name": f"{sw['name']}@{v:g}", "fraction": v} for v in [0.0, *fr]]
    res = run_conditions(config, seed, conds)
    f, curves = _summary({"healthy": res["healthy"]}), {}
    for sw in config["sweeps"]:
        name = sw["name"]
        rows = [res[f"{name}@{v:g}"] for v in [0.0, *fr]]
        for key in THRESHOLD_KEYS:
            top = f[f"healthy.{key}"] + f[f"healthy.{key}.sem"]     # top of the healthy range, as we read it
            means = [_mean(r, key) for r in rows]
            f[f"{name}.threshold.{key}"] = _boundary([0.0, *fr], means, top)
            f[f"{name}.first_below.{key}"] = next((v for v, m in zip([0.0, *fr], means) if m <= top), float("nan"))
        for key in ("beta.STN", "beta.D2", "plv2", "rate.STN"):
            f[f"{name}.trend.{key}"] = trend([0.0, *fr], [_mean(r, key) for r in rows])
        for key in rows[0][0]:
            f[f"{name}.off.{key}"], f[f"{name}.max.{key}"] = _mean(rows[0], key), _mean(rows[-1], key)
        f[f"{name}.off/healthy.beta.STN"] = f[f"{name}.off.beta.STN"] / f["healthy.beta.STN"]
        f[f"{name}.max/off.beta.STN"] = f[f"{name}.max.beta.STN"] / f[f"{name}.off.beta.STN"]
        for key in CURVE_KEYS:
            curves[f"{name}_{key}"] = {"x": [0.0, *fr], "y": [_mean(r, key) for r in rows], "kind": "curve"}
    return {"features": _table(f), **curves}


def freq_map(config: dict, seed: int) -> dict:
    """At each frequency, the smallest fraction that keeps STN beta at the healthy level, and the
    smallest that keeps the D2/D1 rate ratio below 1; then the two averaged over the frequency ranges
    the text names."""
    fr, hz = [float(v) for v in config["fractions"]], [float(v) for v in config["frequencies_hz"]]
    conds = [{**config["healthy"], "name": "healthy"}, {"name": "pd"}]
    conds += [{"name": f"{h:g}Hz@{v:g}", "frequency_hz": h, "fraction": v} for h in hz for v in fr]
    res = run_conditions(config, seed, conds)
    f = _summary({k: res[k] for k in ("healthy", "pd")})
    top = f["healthy.beta.STN"] + f["healthy.beta.STN.sem"]
    beta, ratio = [], []
    for h in hz:
        rows = [res["pd"]] + [res[f"{h:g}Hz@{v:g}"] for v in fr]
        beta.append(_boundary([0.0, *fr], [_mean(r, "beta.STN") for r in rows], top))
        ratio.append(_boundary([0.0, *fr], [_mean(r, "d2_d1") for r in rows], np.nextafter(1.0, 0.0)))
    beta, ratio, h = np.array(beta), np.array(ratio), np.array(hz)
    for name, m in (("low", h < 85), ("mid", (h >= 85) & (h <= 125)), ("high", h > 125)):     # the text's ranges
        if m.any():
            f[f"boundary.{name}"] = float(beta[m].mean())
    for a in ("low", "high"):
        if {f"boundary.{a}", "boundary.mid"} <= set(f):
            f[f"boundary.mid-{a}"] = f["boundary.mid"] - f[f"boundary.{a}"]
    f["boundary.never_reached"] = float((beta > fr[-1]).sum())
    f["rebalancing_below_beta"] = float((ratio < beta).mean())       # share of the frequencies
    out = {"features": _table(f), "beta_boundary": {"x": hz, "y": beta.tolist(), "kind": "curve"},
           "ratio_boundary": {"x": hz, "y": ratio.tolist(), "kind": "curve"}}
    for v in fr:
        out[f"beta_STN@{v:g}"] = {"x": hz, "y": [_mean(res[f"{q:g}Hz@{v:g}"], "beta.STN") for q in hz], "kind": "curve"}
    return out


def synapses(config: dict, seed: int) -> dict:
    """The three synapses onto a GPe-TI cell under the printed train. `settle_ms` is when the
    conductance peaks are within `settle_within` of their last value for good (our criterion)."""
    from plants.parkinsons.ahmadipour2026.model import synapse_response
    from plants.parkinsons.ahmadipour2026.params import CELLS, PROJECTIONS, STP_TYPES

    w = next(q.w for q in PROJECTIONS if (q.pre, q.post) == ("STN", "GPe-TI"))
    t = np.arange(0.0, config["train_ms"], config["interval_ms"])
    f, out = {}, {}
    for kind in STP_TYPES:
        r = synapse_response(kind, t, w, CELLS["GPe-TI"].tau_ex, config.get("stp_order", "before"))
        g, end = r["g_peak"], r["g_peak"][-1]
        away = np.flatnonzero(np.abs(g / end - 1) > config["settle_within"])
        f[f"{kind}.settle_ms"] = float(t[away[-1] + 1]) if len(away) else 0.0
        f[f"{kind}.peak_nS"], f[f"{kind}.steady_nS"] = float(g.max()), float(end)
        f[f"{kind}.peak_ms"] = float(t[g.argmax()])
        f[f"{kind}.peak/steady"] = float(g.max() / end)
        out |= {f"{q}_{kind}": {"x": t.tolist(), "y": r[q].tolist(), "kind": "curve"} for q in ("F", "D", "g_peak")}
    return {"features": _table(f), **out}
