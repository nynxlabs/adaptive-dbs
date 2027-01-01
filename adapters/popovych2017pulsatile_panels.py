"""pawtrace panel entries for Popovych, Lysyansky, Rosenblum, Pikovsky & Tass 2017 (PLOS ONE
12:e0173363), `fn(config, seed) -> series`.

conditions   each listed condition's measures: <R>, LFP period and size, amount of stimulation
efficiency   sweeps over K: power-law exponents and the amount of stimulation at given <R>
regions      sweeps over tau: the share of delays at which <R> falls below the paper's levels

A condition is {name, coupling: strong|weak, law: none|ldf|ndf, waveform: smooth|A|B|C|D, K,
tau_ms, pw_ms, noise, calibrate}. It runs on `networks` draws of the cells: the first ones of the
wave-free list that `networks_files` names for its coupling (adapters/wave_free.py), else seeds seed,
seed + 1, ... Every run of a network starts from that network's one saved spin-up. A condition's value
is the mean of its runs' time averages over [t_from_s, t_end_s]. Runs are independent: they go to a
process pool (RL_DBS_WORKERS, default 1) and each finished one is kept under
runs/popovych2017pulsatile-cache/, keyed by its settings and by the code, so an interrupted panel picks
up where it stopped.

Only the unstimulated network has been run. The conditions that stimulate are written and tested on
short runs.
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

from adapters import wave_free

ROOT = Path(__file__).resolve().parents[1]
PLANT = tuple(f"plants/parkinsons/popovych2019/{f}.py" for f in ("params", "model", "controlled"))
CODE = (*PLANT, "plants/parkinsons/popovych2019/analysis.py", "plants/parkinsons/popovych2017pulsatile/params.py",
        "plants/parkinsons/popovych2017pulsatile/controlled.py",
        "controllers/parkinsons/popovych2017pulsatile/nonlinear_delayed_feedback.py", "adapters/popovych2017pulsatile_panels.py",
        "adapters/interface.py", "adapters/pairing.py", *wave_free.CODE)
RUN_KEYS = ("spinup_s", "t_stim_s", "t_from_s", "t_end_s", "min_silence_ms", "other_silences_ms")
MEASURES = ("R", "R_sd", "phase_coverage", "wave_share", "period_ms", "lfp_sd", "x_sd", "x_abs", "amount", "stn_rate_hz")
CHOSEN = 3          # how many networks a wave-free list holds


# ---------------------------------------------------------------- one run


def _network(cond: dict):
    from plants.parkinsons.popovych2017pulsatile import STRONG, WEAK

    return {"strong": STRONG, "weak": WEAK}[cond["coupling"]]


def _spun_up(task: dict) -> tuple[np.ndarray, np.ndarray]:
    """The network's state after its spin-up, on disk because every condition shares it, in the files
    the wave-free search saves."""
    d = wave_free.spun_up(_network(task["condition"]), task["network_seed"], task["spinup_s"], _cache_dir())
    return d["y"], d["f"]


def network_seeds(config: dict, coupling: str, seed: int) -> list[int]:
    """A condition's networks: the first `networks` of its coupling's wave-free list, or seed, seed + 1, ..."""
    n, named = int(config["networks"]), bool((config.get("networks_files") or {}).get(coupling))
    if named and n > CHOSEN:
        raise ValueError(f"{n} networks asked for, {CHOSEN} are chosen")
    keys = {**config, "networks": CHOSEN if named else n}
    return wave_free.network_seeds(keys, coupling, _network({"coupling": coupling}), seed)[:n]


def simulate(task: dict) -> dict:
    """One run, reduced to the paper's measures over [t_from_s, t_end_s]."""
    from adapters.interface import SignalNeed, StimCommand
    from adapters.pairing import Adapter
    from controllers.parkinsons.popovych2017pulsatile import Calibration, DelayedFeedback
    from plants.parkinsons.popovych2017pulsatile import FINE, NUMERICS, FeedbackPlantConfig, Popovych2017PulsatilePlant
    from plants.parkinsons.popovych2017pulsatile.controlled import FeedbackPulse
    from plants.parkinsons.popovych2019 import analysis as an
    from plants.parkinsons.popovych2019.controlled import LFP, X

    cond, seed = task["condition"], task["network_seed"]
    net, law, waveform = _network(cond), cond["law"], cond.get("waveform", "D")
    pw = cond.get("pw_ms", 0.5)
    cfg = FeedbackPlantConfig(network=net, waveform=waveform, pulse=FeedbackPulse(pw_ms=pw),
                              numerics=FINE if pw == 0.2 else NUMERICS, noise=cond.get("noise", 0.0),
                              spinup_s=task["spinup_s"])
    plant = Popovych2017PulsatilePlant(cfg, seed, {seed: _spun_up(task)} if task["spinup_s"] else None)
    caps = plant.capabilities
    rate, dt_s = caps.signal(X).rate_hz, caps.min_step_s
    a, b = task["t_from_s"], task["t_end_s"]
    steps = int(np.ceil(b / dt_s - 1e-6))
    lfp, x = [], []
    ctl = None
    if law == "none":                             # nothing to pair: the plant alone
        plant.reset(seed)
        take = lambda: plant.step(dt_s, StimCommand(on=False)).observation      # noqa: E731
    else:
        ctl = DelayedFeedback(SignalNeed(X, "1", rate), cond["K"], law=law, tau_s=cond["tau_ms"] / 1000.0,
                              period_s=net.filter_period_ms / 1000.0, control_period_s=dt_s, t_start_s=task["t_stim_s"],
                              calibration=Calibration() if cond.get("calibrate") else None)
        pair = Adapter(ctl, plant)
        pair.reset(seed)
        take = lambda: pair.step().observation    # noqa: E731    (no Trace: a smooth run has 3250 records a second)
    for i in range(1, steps + 1):
        obs = take()
        if obs.t_end_s > a + 1e-9:                # the step that crosses a is kept whole: at most 1/130 s extra
            lfp.append(obs.values[LFP])
            x.append(obs.values[X])
        if i % 4096 == 0:                         # long smooth runs: keep only what the window needs
            plant.drop_spikes_before((a - 10.0) * 1000.0)
            if ctl is not None and obs.t_end_s < a:
                ctl.log.clear()
    lfp, x = np.concatenate(lfp), np.concatenate(x)
    t, c = plant.spikes()
    grid = np.arange(a * 1000.0, b * 1000.0, 10.0)

    def order(min_silence_ms: float) -> tuple[np.ndarray, float]:
        """R(t) between the first and last time at which 95% of the cells have a phase, and the
        share of the window where they do; no <R> if that's under half of it (our choice)."""
        r, m = an.order_parameter(an.burst_onsets(t, c, net.n, min_silence_ms), grid)
        good = np.flatnonzero(m >= 0.95 * net.n)
        share = len(good) / len(grid)
        return (r[good[0]:good[-1] + 1] if share >= 0.5 else np.full(1, np.nan)), share

    r, coverage = order(task["min_silence_ms"])
    out = {
        "R": float(r.mean()), "R_sd": float(r.std()), "phase_coverage": coverage,
        "wave_share": wave_free.wave_share(an.burst_onsets(t, c, net.n, task["min_silence_ms"]), a, b),
        "R_other_silences": {f"{q:g}": float(order(q)[0].mean()) for q in task.get("other_silences_ms", [])},
        "period_ms": an.lfp_period_ms(lfp, 1000.0 / rate),
        "lfp_sd": float(lfp.std()), "x_sd": float(x.std()), "x_abs": float(np.abs(x).mean()),
        "amount": float(np.mean([v for s, v in ctl.log if s >= a - 1e-9])) if ctl else 0.0,
        "stn_rate_hz": float(((t >= a * 1000) & (c < net.n)).sum() / net.n / (b - a)),
    }
    if ctl is not None and ctl.path:
        out["path"] = [list(p) for p in ctl.path[::10]]       # once a second
    return out


# ---------------------------------------------------------------- many runs


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _code_hash(files: tuple[str, ...] = CODE) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:16]


def _cache_dir() -> Path:
    return Path(os.environ.get("POPOVYCH2017P_CACHE", ROOT / "runs/popovych2017pulsatile-cache"))


def _use_cache_dir(path: str) -> None:
    os.environ["POPOVYCH2017P_CACHE"] = path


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
    if os.environ.get("SCRUFF_PROGRESS"):
        Path(os.environ["SCRUFF_PROGRESS"]).write_text(f"{done}/{total}")


def run_conditions(config: dict, seed: int, conditions: list[dict]) -> dict[str, list[dict]]:
    """name -> that condition's runs, one per network."""
    if len({c["name"] for c in conditions}) != len(conditions):
        raise ValueError("condition names must differ")
    code, keys = _code_hash(), {k: config[k] for k in RUN_KEYS if k in config}
    out: dict[str, list] = {c["name"]: [None] * int(config["networks"]) for c in conditions}
    todo = []
    for cond in conditions:
        for i, s in enumerate(network_seeds(config, cond["coupling"], seed)):
            task = {**keys, "condition": {k: v for k, v in cond.items() if k != "name"}, "network_seed": s}
            f = _cache_file(task, code)
            if f.exists():
                out[cond["name"]][i] = json.loads(f.read_text())["result"]
            else:
                todo.append((cond["name"], i, task))
    first = list({(t["condition"]["coupling"], t["network_seed"]): t for _, _, t in todo if t["spinup_s"]}.values())
    total = sum(map(len, out.values())) + len(first)
    done = total - len(first) - len(todo)
    _log(f"{total} runs and spin-ups, {total - done} to do")
    _progress(done, total)
    with ProcessPoolExecutor(int(os.environ.get("RL_DBS_WORKERS", "1")), initializer=_use_cache_dir,
                             initargs=(str(_cache_dir()),)) as pool:
        for fut in as_completed([pool.submit(_spun_up, t) for t in first]):
            fut.result()
            done += 1
            _progress(done, total)
        futs = {pool.submit(_run_task, t, code): (name, i) for name, i, t in todo}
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
    return float(np.mean([r[key] for r in rs]))       # one run without a value makes the mean nan


def _summary(res: dict[str, list[dict]]) -> dict:
    f = {}
    for name, rs in res.items():
        for key in MEASURES:
            f[f"{name}.{key}"] = _mean(rs, key)
        for q in rs[0]["R_other_silences"]:
            f[f"{name}.R_silence{q}"] = float(np.mean([r["R_other_silences"][q] for r in rs]))
        for i, r in enumerate(rs):
            f[f"{name}.net{i}.R"] = r["R"]
        f[f"{name}.R_run_sd"] = float(np.std([r["R"] for r in rs], ddof=1)) if len(rs) > 1 else float("nan")
    return f


def conditions(config: dict, seed: int) -> dict:
    res = run_conditions(config, seed, config["conditions"])
    feats, curves = _summary(res), {}
    for name, rs in res.items():
        for i, r in enumerate(rs):
            if "path" in r:
                t, K, tau, amp = np.array(r["path"]).T
                for key, v in (("K", K), ("tau_ms", 1000 * tau), ("lfp_amplitude", amp)):
                    curves[f"{key}_{name}_net{i}"] = {"x": t.tolist(), "y": v.tolist(), "kind": "curve"}
                feats[f"{name}.net{i}.K_end"], feats[f"{name}.net{i}.tau_ms_end"] = K[-1], 1000 * tau[-1]
    return {"features": _table(feats), **curves}


def exponent(K: np.ndarray, v: np.ndarray, r: np.ndarray, r_max: float) -> float:
    """Slope of log v over log K where <R> <= r_max; nan with under three points, or if
    any K has no <R>."""
    if np.isnan(r).any():
        return float("nan")
    ok = (r <= r_max) & (v > 0)
    return float(np.polyfit(np.log(K[ok]), np.log(v[ok]), 1)[0]) if ok.sum() >= 3 else float("nan")


def amount_at(r: np.ndarray, amount: np.ndarray, level: float) -> float:
    """The amount of stimulation at which a sweep, joined in order of K, first reaches <R> = level
    on the way down (log-log line between neighbours); nan if it never does."""
    for r0, r1, a0, a1 in zip(r[:-1], r[1:], amount[:-1], amount[1:]):
        if r0 >= level >= r1 and r0 > r1:
            s = np.log(level / r0) / np.log(r1 / r0)
            return float(np.exp(np.log(a0) + s * np.log(a1 / a0)))
    return float("nan")


def _sweep(config: dict, seed: int, key: str, values: str) -> tuple[dict, dict]:
    """Every sweep's conditions at once. The results by sweep and value, and the summary table."""
    conds = [{**{k: v for k, v in sw.items() if k != values}, key: v, "name": f"{sw['name']}@{v:g}"}
             for sw in config["sweeps"] for v in sw.get(values, config.get(values))]
    res = run_conditions(config, seed, conds)
    by = {sw["name"]: {v: res[f"{sw['name']}@{v:g}"] for v in sw.get(values, config.get(values))}
          for sw in config["sweeps"]}
    return by, _summary(res)


def efficiency(config: dict, seed: int) -> dict:
    by, feats = _sweep(config, seed, "K", "K_values")
    out = {}
    for name, runs in by.items():
        K = np.array(list(runs), dtype=float)
        r, x, s = (np.array([_mean(rs, k) for rs in runs.values()]) for k in ("R", "x_abs", "amount"))
        feats[f"{name}.exponent_R"] = exponent(K, r, r, config["fit_r_max"])
        feats[f"{name}.exponent_lfp"] = exponent(K, x, r, config["fit_r_max"])
        for level in config["levels"]:
            feats[f"{name}.amount_at_{level:g}"] = amount_at(r, s, level)
        for k, v in (("R", r), ("lfp", x), ("amount", s)):
            out[f"{k}_{name}"] = {"x": K.tolist(), "y": v.tolist(), "kind": "curve"}
    for a, b in config.get("ratios", []):          # above 1: b reaches that <R> with less stimulation
        for level in config["levels"]:
            feats[f"ratio.{a}.{b}.at_{level:g}"] = feats[f"{a}.amount_at_{level:g}"] / feats[f"{b}.amount_at_{level:g}"]
    return {"features": _table(feats), **out}


def longest_run(inside: np.ndarray) -> np.ndarray:
    """Only the longest unbroken stretch of True (the first of equals)."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(int), [0]])))
    out = np.zeros(len(inside), dtype=bool)
    if len(edges):
        a, b = max(zip(edges[::2], edges[1::2]), key=lambda e: e[1] - e[0])
        out[a:b] = True
    return out


def regions(config: dict, seed: int) -> dict:
    """Shares are of the tau grid, over (0, 250) ms. A delay without an <R> (cells that stopped
    bursting) counts as outside every region and is counted in `undefined`; where a share should be
    small, `share_at_most_` counts it as inside, so silence never helps a gate."""
    by, feats = _sweep(config, seed, "tau_ms", "tau_values_ms")
    out, r = {}, {}
    for name, runs in by.items():
        r[name] = np.array([_mean(rs, "R") for rs in runs.values()])
        for level in config["levels"]:
            feats[f"{name}.share_under_{level:g}"] = float((r[name] < level).mean())
            feats[f"{name}.share_at_most_{level:g}"] = float((~(r[name] >= level)).mean())
        feats[f"{name}.undefined"] = float(np.isnan(r[name]).mean())
        ok = ~np.isnan(r[name])
        out[f"R_{name}"] = {"x": [float(v) for v, q in zip(runs, ok) if q], "y": r[name][ok].tolist(), "kind": "curve"}
    for a, b in config.get("differences", []):
        for level in config["levels"]:
            feats[f"diff.{a}.{b}.under_{level:g}"] = feats[f"{a}.share_under_{level:g}"] - feats[f"{b}.share_at_most_{level:g}"]
    for g, names in config.get("largest", {}).items():
        for level in config["levels"]:
            feats[f"largest.{g}.under_{level:g}"] = max(feats[f"{n}.share_under_{level:g}"] for n in names)
    for strong, weak, which in config.get("carry_over", []):   # weak coupling, at the delays that work at strong coupling
        inside = r[strong] < config["region_level"]
        if which == "largest":
            inside = longest_run(inside)
        kept = r[weak][inside] <= config["not_enhanced_max"]
        feats[f"carry.{strong}.{weak}"] = float(kept.mean()) if inside.any() else float("nan")
    return {"features": _table(feats), **out}
