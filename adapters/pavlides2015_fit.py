"""The fit of Pavlides, Hogan & Bogacz 2015 (Eq. 6, Table 2), going off the paper.

From the paper (Models, Fitting): the cost, the targets, the 15 parameters, ranges, simulated annealing,
200 runs per model. We didn't find the values of the starting points, the annealing schedule, the stopping
rule or the range penalty. Ours: uniform random starts, a fixed number of cost
evaluations per chain, geometric cooling, Gaussian steps on three random parameters at a time that
shrink with the temperature, and reflection at the range limits instead of a penalty.

Each finished chain is one JSON file, so a stopped run carries on where it was.
Delete the cache folder after changing the model, the cost or the annealing: finished chains are read, not rerun.
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from adapters.pavlides2015_panels import cycle_stats
from plants.parkinsons.pavlides2015 import CAPTION_A, CAPTION_C, Params, block, simulate
from plants.parkinsons.pavlides2015.params import FITTED

# Table 2
TARGET = {"S": {"min": 5.0, "mean": 65.0, "max": 125.0}, "G": {"min": 45.0, "mean": 100.0, "max": 155.0}}
TARGET_HZ, K_FREQ = 14.0, 20.0  # Table 2, Eq. 6
CUTS = ("w_SG", "w_GS", "w_CS")

# Table 1; the weights from Models, Fitting
RANGES = {w: (0.0, 10.0) for w in FITTED if w.startswith("w_")} | {
    "T_CC": (1.0, 10.0), "tau_E": (10.0, 20.0), "tau_I": (10.0, 20.0), "B_E": (0.0, 20.0), "B_I": (0.0, 20.0),
    "M_E": (50.0, 80.0), "M_I": (200.0, 330.0)}
B_MIN = 1e-3  # Eq. 2 divides by B, so a range that starts at 0 starts just above it


def ranges(model: str, input_max: float) -> dict[str, tuple[float, float]]:
    """Ranges per fitted parameter. `input_max`, the upper limit of C and Str, is required. Our run
    used 300 (30 in the paper)."""
    r = RANGES | {"C": (0.0, input_max), "Str": (0.0, input_max)}
    r |= {b: (B_MIN, r[b][1]) for b in ("B_E", "B_I")}
    if model == "resonance":
        r["w_SC"] = (0.0, 0.0)
    elif model != "feedback":
        raise ValueError(f"model must be resonance or feedback, not {model!r}")
    return r


def cost_terms(p: Params, *, last_term: str, t_ms: float = 1500.0, window_ms: int = 500,
               dt: float = 0.25) -> dict[str, float]:
    """Eq. 6, line by line. `last_term` is how we read its last line: "one_sided" (our run) counts
    only amplitude lost to the striatal block, as the text says; "squared" squares the difference either way."""
    every = round(1.0 / dt)
    x = simulate(p, t_ms, every=every, dt=dt)[1][-window_ms:, :, 0]
    s = {q: cycle_stats(x[:, i]) for i, q in enumerate("SG")}
    lanes = [block(p, c, cycle_stats(x[:, 2])["mean"]) for c in CUTS] + [block(p, "Str")]
    amp = np.ptp(simulate(lanes, t_ms, every=every, dt=dt)[1][-window_ms:, :2, :], axis=0)  # (S/G, lane)
    data_amp = np.array([TARGET[q]["max"] - TARGET[q]["min"] for q in "SG"])
    lost = data_amp - amp[:, 3]
    if last_term == "one_sided":
        lost = np.maximum(lost, 0.0)
    elif last_term != "squared":
        raise ValueError(f"last_term must be one_sided or squared, not {last_term!r}")
    return {"rates": float(sum((TARGET[q][k] - s[q][k]) ** 2 for q in "SG" for k in TARGET[q])),
            "frequency": K_FREQ * (TARGET_HZ - s["S"]["freq"]) ** 2,
            "cuts": float((amp[:, :3] ** 2).sum()), "striatum": float((lost ** 2).sum())}


def _reflect(x, lo, hi):
    span = np.where(hi > lo, hi - lo, 1.0)
    y = np.mod(x - lo, 2 * span)
    return np.where(hi > lo, lo + np.where(y > span, 2 * span - y, y), lo)


def anneal(model: str, seed: int, *, evals: int, input_max: float, last_term: str,
           T_hi: float = 1e4, T_lo: float = 10.0, step_hi: float = 0.2, step_lo: float = 0.01) -> dict:
    """One chain: the best set it saw and that set's cost."""
    r = ranges(model, input_max)
    lo, hi = np.array([r[k] for k in FITTED]).T
    free = np.nonzero(hi > lo)[0]
    rng = np.random.default_rng([seed, ("resonance", "feedback").index(model)])

    def cost(x):
        return sum(cost_terms(Params(**dict(zip(FITTED, map(float, x)))), last_term=last_term).values())

    x = lo + rng.random(len(lo)) * (hi - lo)
    c = cost(x)
    best, best_c = x, c
    for i in range(1, evals):
        a = i / evals
        T, step = T_hi * (T_lo / T_hi) ** a, step_hi * (step_lo / step_hi) ** a
        y, pick = x.copy(), rng.choice(free, 3, replace=False)
        y[pick] += step * (hi - lo)[pick] * rng.standard_normal(3)
        y = _reflect(y, lo, hi)
        cy = cost(y)
        if cy <= c or rng.random() < np.exp((c - cy) / T):
            x, c = y, cy
            if c < best_c:
                best, best_c = x, c
    return {"model": model, "seed": seed, "cost": float(best_c), "params": dict(zip(FITTED, map(float, best)))}


def _chain(job) -> dict:
    path, model, seed, kw = job
    if path.exists():
        return json.loads(path.read_text())
    out = anneal(model, seed, **kw)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(path)
    return out


def refit_features(config: dict, seed: int) -> dict[str, float]:
    """Run (or resume) every chain, then describe the ten best sets of each model. Chain i of a run
    uses seed 1000 * seed + i."""
    kw = {"evals": int(config["evals"]), "input_max": float(config["input_max"]), "last_term": config["last_term"]}
    chains = int(config["chains"])
    key = hashlib.sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:10]
    folder = Path(config.get("cache", "runs/pavlides2015-refit")) / key
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(folder / f"{m}-{1000 * seed + i}.json", m, 1000 * seed + i, kw)
            for m in ("resonance", "feedback") for i in range(chains)]
    with ProcessPoolExecutor(int(os.environ.get("SCRUFF_WIDTH", config.get("workers", 1)))) as pool:
        done = list(pool.map(_chain, jobs))
    f: dict[str, float] = {}
    for m in ("resonance", "feedback"):
        top = sorted((d for d in done if d["model"] == m), key=lambda d: d["cost"])[:10]
        f[f"{m}_best_cost"], f[f"{m}_tenth_cost"] = top[0]["cost"], top[-1]["cost"]
        sets = [Params(**d["params"]) for d in top]
        intact = simulate(sets, 3000.0)[1][-1000:]
        cut = simulate([block(p, "w_SC") for p in sets], 3000.0)[1][-1000:]
        amp, amp_cut = np.ptp(intact, axis=0), np.ptp(cut, axis=0)
        f[f"{m}_cortex_oscillates"] = float(np.mean(amp[2] > 1.0))
        f[f"{m}_long_loop_critical"] = float(np.mean(amp_cut[0] <= 0.5 * amp[0]))
        for i, p in enumerate(sets):
            f |= {f"{m}_{i}_stn_gpe": float(np.sqrt(p.w_SG * p.w_GS)), f"{m}_{i}_cortex": p.w_CC,
                  f"{m}_{i}_long": float(np.sqrt(p.w_CS * p.w_SC))}
    for name, s in (("caption_a", CAPTION_A), ("caption_c", CAPTION_C)):
        f[f"{name}_cost"] = sum(cost_terms(Params(**s), last_term=kw["last_term"]).values())
    return f
