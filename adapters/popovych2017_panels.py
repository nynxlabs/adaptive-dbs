"""pawtrace panel entries for Popovych, Lysyansky & Tass 2017 (`fn(config, seed) -> series`).

gap-nostim      the two unstimulated networks: order parameter and LFP period (Fig. 2, S4A)
gap-weak        LDF and NDF on the weakly synchronized network, four gaps (values printed in S5)
gap-examples    LDF, NDF and HF DBS at the settings of Fig. 4, 5 and S2, compared with each other
gap-ldf-gain    LDF as K steps up: where synchrony returns without a gap, and the power law with one
gap-ndf-gain    NDF as K steps up: the power laws at gaps of 1, 2 and 5 ms

Only gap-nostim has been run. The others, which stimulate, are written and tested on short runs.

Every condition is run on `networks` draws of the cells: the wave-free ones that `networks_files` names a list for
(adapters/wave_free.py), else seeds seed, seed + 1, ... A run is one long simulation read over one or more windows: one
per K when K steps up and the state carries on, else a single one. Each window's value is a time average, and a
condition's value is the mean over its networks. Finished runs are kept under runs/popovych2017-cache/, keyed by their
settings and by the code that computes them, so an interrupted panel picks up where it stopped.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from adapters import run_pool, wave_free

CODE = ("plants/parkinsons/popovych2019/params.py", "plants/parkinsons/popovych2019/model.py",
        "plants/parkinsons/popovych2019/controlled.py", "plants/parkinsons/popovych2017/__init__.py",
        "plants/parkinsons/popovych2019/analysis.py",
        "controllers/parkinsons/popovych2017/scheduled_feedback.py", "adapters/popovych2017_panels.py", "adapters/run_pool.py",
        "adapters/interface.py", "adapters/pairing.py", *wave_free.CODE)
F_HZ = 130.0


# ---------------------------------------------------------------- one run


def plan(cond: dict, config: dict) -> dict:
    """A condition's K schedule and the windows its values are read over: {points, hold, windows, t_end_s}."""
    start = config["t_stim_s"]
    if "continuation" in cond:
        c = {**config["continuation"], **cond["continuation"]}
        at = [start + i * c["step_s"] for i in range(len(c["K"]))]
        return {"points": [[t, k] for t, k in zip(at, c["K"])], "hold": True,
                "windows": [[k, t + c["skip_s"], t + c["step_s"]] for t, k in zip(at, c["K"])],
                "t_end_s": at[-1] + c["step_s"]}
    ramp = cond.get("ramp_s", 0.0)
    points = [[start, 0.0], [start + ramp, cond["K"]]] if ramp else [[start, cond["K"]]]
    return {"points": points, "hold": not ramp, "windows": [[cond["K"], cond["t_from_s"], cond["t_end_s"]]],
            "t_end_s": cond["t_end_s"]}


def _plant_config(task: dict):
    from plants.parkinsons import popovych2017
    from plants.parkinsons.popovych2019 import PlantConfig, PulseShape

    # a bound of ours on S, which only has to stay out of the way
    return PlantConfig(network=getattr(popovych2017, task["network"]), spinup_s=task["spinup_s"],
                       pulse=PulseShape(gap_ms=task["gap_ms"]), amplitude_limit=1e6)


def _spun_up(task: dict) -> tuple[np.ndarray, np.ndarray]:
    """The network's state after its unstimulated spin-up, shared by every run of that network."""
    d = wave_free.spun_up(_plant_config(task).network, task["network_seed"], task["spinup_s"], task["folder"])
    return d["y"], d["f"]


def simulate(task: dict) -> dict:
    """One run; the paper's measures over each of its windows."""
    from adapters.interface import SignalNeed
    from adapters.pairing import Adapter
    from controllers.parkinsons.popovych2017 import Schedule, ScheduledFeedback
    from plants.parkinsons.popovych2019 import Popovych2019Plant
    from plants.parkinsons.popovych2019 import analysis as an
    from plants.parkinsons.popovych2019.controlled import LFP, X

    cfg, seed = _plant_config(task), task["network_seed"]
    plant = Popovych2019Plant(cfg, seed=seed, spun_up={seed: _spun_up(task)} if cfg.spinup_s else None)
    rate = plant.capabilities.signal(X).rate_hz
    ctl = ScheduledFeedback(
        SignalNeed(X, "1", rate), Schedule(task["points"], task["hold"]), signal=task["signal"],
        control_period_s=1.0 / F_HZ, tau_s=task["tau_ms"] / 1000.0 if task["signal"] != "constant" else None,
        period_s=cfg.network.filter_period_ms / 1000.0 if task["signal"] == "ndf" else None)
    trace = Adapter(ctl, plant).run(round(task["t_end_s"] * F_HZ) / F_HZ, seed=seed)

    n = cfg.network.n
    t, c = plant.spikes()
    t, c = t[c < n], c[c < n]
    onsets = {q: an.burst_onsets(t, c, n, q) for q in (task["min_silence_ms"], *task["other_silences_ms"])}
    x, lfp, log = trace.signal(X), trace.signal(LFP), np.array(ctl.log)
    out = []
    for K, a, b in task["windows"]:
        grid = np.arange(a * 1000.0, b * 1000.0, 10.0)

        def order(q: float) -> tuple[float, float, float]:
            """<R> and its SD over the points where at least 95% of the cells have a phase, and their share."""
            r, m = an.order_parameter(onsets[q], grid)
            r = r[m >= 0.95 * n]
            return (float(r.mean()), float(r.std()), len(r) / len(grid)) if len(r) else (float("nan"), float("nan"), 0.0)

        r, sd, coverage = order(task["min_silence_ms"])
        i, j = round(a * rate), round(b * rate)
        w = (log[:, 0] >= a - 1e-9) & (log[:, 0] < b - 1e-9)
        out.append({
            "K": K, "R": r, "R_sd": sd, "phase_coverage": coverage,
            "R_other_silences": {f"{q:g}": order(q)[0] for q in task["other_silences_ms"]},
            "amount": float(log[w, 2].mean()), "lfp_abs": float(np.abs(x[i:j]).mean()),
            "wave_share": wave_free.wave_share(onsets[task["min_silence_ms"]], a, b),
            "period_ms": an.lfp_period_ms(lfp[i:j], 1000.0 / rate),
            "stn_rate_hz": float(((t >= a * 1000) & (t < b * 1000)).sum() / n / (b - a)),
        })
    return {"windows": out}


# ---------------------------------------------------------------- many runs


def tasks_for(config: dict, seed: int, cond: dict) -> list[dict]:
    from plants.parkinsons import popovych2017

    keys = {k: config[k] for k in ("spinup_s", "min_silence_ms", "other_silences_ms")} | {"folder": str(_folder())}
    return [{**keys, **plan(cond, config), "network": cond["network"], "network_seed": s,
             "signal": cond["signal"], "tau_ms": cond.get("tau_ms"), "gap_ms": cond.get("gap_ms", 0.0)}
            for s in wave_free.network_seeds(config, cond["network"], getattr(popovych2017, cond["network"]), seed)]


def _folder() -> Path:
    return Path(os.environ.get("POPOVYCH2017_CACHE", run_pool.ROOT / "runs/popovych2017-cache"))


def run_conditions(config: dict, seed: int) -> dict[str, list[list[dict]]]:
    """name -> per network, the measures of each window."""
    tasks = {c["name"]: tasks_for(config, seed, c) for c in config["conditions"]}
    res = run_pool.run_all(
        simulate, tasks, folder=_folder(), code=run_pool.code_hash(CODE), size=lambda t: t["t_end_s"],
        before=_spun_up if config["spinup_s"] else None, shared=lambda t: [t["network"], t["network_seed"]])
    return {name: [r["windows"] for r in runs] for name, runs in res.items()}


# ---------------------------------------------------------------- panels


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


def _mean(runs: list[list[dict]], window: int, key: str) -> float:
    return float(np.mean([r[window][key] for r in runs]))           # one network without a value makes it nan


def conditions(config: dict, seed: int) -> dict:
    """The measures of every single-window condition, and the ratios the config asks for."""
    res, f = run_conditions(config, seed), {}
    for name, runs in res.items():
        for key in ("R", "R_sd", "amount", "lfp_abs", "period_ms", "stn_rate_hz", "phase_coverage", "wave_share"):
            f[f"{name}.{key}"] = _mean(runs, 0, key)
        for q in runs[0][0]["R_other_silences"]:
            f[f"{name}.R_silence{q}"] = float(np.mean([r[0]["R_other_silences"][q] for r in runs]))
        for i, r in enumerate(runs):
            f[f"{name}.net{i}.R"] = r[0]["R"]
    for a, b in config.get("amount_ratios", []):
        f[f"amount_ratio.{a}.{b}"] = f[f"{a}.amount"] / f[f"{b}.amount"] if f[f"{b}.amount"] else float("nan")
    return {"features": _table(f)}


def slope(K: np.ndarray, y: np.ndarray, lo: float, hi: float) -> float:
    """Least-squares exponent of y ~ K^g over lo <= K <= hi, in log-log."""
    use = (K >= lo * (1 - 1e-9)) & (K <= hi * (1 + 1e-9))
    if use.sum() < 3 or not (np.isfinite(y[use]).all() and (y[use] > 0).all()):
        return float("nan")
    return float(np.polyfit(np.log(K[use]), np.log(y[use]), 1)[0])


def jump(K: np.ndarray, r: np.ndarray) -> tuple[float, float, float]:
    """The largest rise of <R> between neighbouring K: (K before it, <R> before it, its size)."""
    i = int(np.argmax(np.diff(r))) if np.isfinite(r).all() else 0
    return (float(K[i]), float(r[i]), float(r[i + 1] - r[i])) if np.isfinite(r).all() else (float("nan"),) * 3


def gain(config: dict, seed: int) -> dict:
    """Each condition's curves over K, its exponents (config `fit`: K range) and its largest jump. The jump is
    found in each network's own curve and then averaged: networks that jump at different K would smear it out of
    the averaged curve."""
    res, f, out = run_conditions(config, seed), {}, {}
    for cond in config["conditions"]:
        name, runs = cond["name"], res[cond["name"]]
        K = np.array([w["K"] for w in runs[0]], dtype=float)
        for key in ("R", "amount", "lfp_abs", "phase_coverage", "wave_share"):
            y = np.array([_mean(runs, w, key) for w in range(len(K))])
            out[f"{key}_{name}"] = {"x": K.tolist(), "y": y.tolist(), "kind": "curve"}
            for k, v in zip(K, y):
                f[f"{name}@{k:g}.{key}"] = v
            if key in ("R", "lfp_abs") and "fit" in cond:
                f[f"{name}.{key}_exponent"] = slope(K, y, *cond["fit"])
        jumps = []
        for i, r in enumerate(runs):
            y = np.array([w["R"] for w in r], dtype=float)
            out[f"R_{name}_net{i}"] = {"x": K.tolist(), "y": y.tolist(), "kind": "curve"}
            jumps.append(jump(K, y))
        for key, per_net in zip(("jump_K", "R_before_jump", "jump_size"), zip(*jumps)):
            f[f"{name}.{key}"] = float(np.mean(per_net))
            for i, v in enumerate(per_net):
                f[f"{name}.net{i}.{key}"] = v
    return {"features": _table(f), **out}
