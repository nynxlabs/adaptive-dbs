"""pawtrace panel entries for Pavlides, Hogan & Bogacz 2015 (`fn(config, seed) -> series`).

pavlides-fig3-resonance, pavlides-fig3-feedback
                     each model intact and with its five blocks (Fig. 3)
pavlides-fig5        the linear model: the weight at which each loop oscillates alone, and how fast
pavlides-fig6a       the feedback model's frequency against the long-loop delay
pavlides-fig6c       the reduced linear model's stability boundary, analytic against simulated
pavlides-fig4-refit  the paper's fit, run again (adapters/pavlides2015_fit.py; hours, not seconds)

The models have no noise, so `seed` changes nothing except in the refit. We didn't find how the paper
measured its runs. Ours: rates sampled every 1 ms; minimum and maximum over the last `window_ms` of a
run; amplitude = maximum - minimum; frequency from the upward crossings of the mid-level, 0 below an
amplitude of 0.5 spk/s; means over whole cycles.
"""
from __future__ import annotations

import numpy as np

from plants.parkinsons.pavlides2015 import Params, block, feedback, resonance, simulate
from plants.parkinsons.pavlides2015.model import BLOCKS
from plants.parkinsons.pavlides2015.stability import (
    dominant_frequency,
    reduced_boundary,
    reduced_simulate,
    threshold,
    unstable_roots,
)

MIN_AMPLITUDE = 0.5  # spk/s; our choice
MODELS = {"resonance": resonance, "feedback": feedback}


def cycle_stats(y: np.ndarray) -> dict[str, float]:
    """Minimum, mean, maximum (spk/s), amplitude and frequency (Hz) of a rate sampled every 1 ms."""
    lo, hi = float(y.min()), float(y.max())
    out = {"min": lo, "mean": float(y.mean()), "max": hi, "amp": hi - lo, "freq": 0.0}
    if hi - lo < MIN_AMPLITUDE:
        return out
    z = y - 0.5 * (lo + hi)
    i = np.nonzero((z[:-1] < 0) & (z[1:] >= 0))[0]
    if len(i) >= 2:
        t = i - z[i] / (z[i + 1] - z[i])
        out["freq"] = float(1000.0 * (len(t) - 1) / (t[-1] - t[0]))
        out["mean"] = float(y[i[0] + 1:i[-1] + 1].mean())
    return out


def _run(params, config: dict) -> tuple[np.ndarray, np.ndarray, int]:
    dt = float(config["dt_ms"])
    t, x = simulate(params, float(config["t_ms"]), every=round(1.0 / dt), dt=dt, history=float(config["history"]))
    return t, x, int(config["window_ms"])


def with_blocks(p: Params, config: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(t, {condition: rates (samples, 4)}): the intact model, then each block (Models, Fitting; Fig. 3). The
    w_CS block uses the intact run's mean E over the measuring window (Models, Fitting)."""
    t, x, n = _run(p, config)
    mean_E = cycle_stats(x[-n:, 2, 0])["mean"]
    _, b, _ = _run([block(p, what, mean_E) for what in BLOCKS], config)
    return t, {"intact": x[:, :, 0]} | {what: b[:, :, i] for i, what in enumerate(BLOCKS)}


def _table(d: dict[str, float]) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _curve(x, y) -> dict:
    return {"x": np.asarray(x, dtype=float).tolist(), "y": np.asarray(y, dtype=float).tolist(), "kind": "curve"}


def fig3(config: dict, seed: int) -> dict:
    """Fig. 3 for `config["model"]`."""
    p = MODELS[config["model"]](config["assignment"])
    t, runs = with_blocks(p, config)
    n = int(config["window_ms"])
    stats = {c: {q: cycle_stats(x[-n:, i]) for i, q in enumerate("SG")} for c, x in runs.items()}
    f = {f"{q}_{k}": stats["intact"][q][k] for q in "SG" for k in ("min", "mean", "max", "amp", "freq")}
    before = np.ptp(runs["intact"][-2 * n:-n, 0])
    f["sustained"] = f["S_amp"] / before if before > 0 else float("nan")
    for c in BLOCKS:
        ratio = [stats[c][q]["amp"] / stats["intact"][q]["amp"] if stats["intact"][q]["amp"] > MIN_AMPLITUDE
                 else float("nan") for q in "SG"]
        f[f"{c}_amp_ratio_max"], f[f"{c}_amp_ratio_min"] = max(ratio), min(ratio)
        f[f"{c}_G_mean"] = stats[c]["G"]["mean"]
    f["w_SC_block_change"] = float(np.abs(runs["w_SC"] - runs["intact"]).max())
    out = {f"{q}_{c}": _curve(t / 1000.0, x[:, i]) for c, x in runs.items() for i, q in enumerate("SGEI")}
    return out | {"features": _table(f)}


def fig5(config: dict, seed: int) -> dict:
    """Fig. 5: each loop alone in the linear model (Results, connection weights)."""
    base = feedback(config["assignment"]).with_(w_SG=0.0, w_GS=0.0, w_CC=0.0, w_CS=0.0, w_SC=0.0)
    alone = {
        "long": lambda w: base.with_(w_CS=w, w_SC=w),
        # the STN has to hear the cortex for its oscillation to count; the weight itself doesn't matter
        "cortex": lambda w: base.with_(w_CC=w, w_CS=1e-9),
        "stn_gpe": lambda w: base.with_(w_SG=w, w_GS=w),
    }
    th = {k: threshold(make) for k, make in alone.items()}
    f = {f"threshold_{k}": v for k, v in th.items()}
    f |= {f"freq_{k}": dominant_frequency(alone[k](1.1 * v)) if np.isfinite(v) else float("nan") for k, v in th.items()}
    below = {k: 0.9 * min(v, 10.0) for k, v in th.items()}
    f["unstable_together"] = float(unstable_roots(base.with_(
        w_SG=below["stn_gpe"], w_GS=below["stn_gpe"], w_CC=below["cortex"], w_CS=below["long"], w_SC=below["long"])) > 0)
    return {"features": _table(f)}


def fig6a(config: dict, seed: int) -> dict:
    """Fig. 6A: both long-loop delays scaled by alpha (Models, effect of delay)."""
    p = feedback(config["assignment"])
    T0 = p.T_CS + p.T_SC
    T = np.arange(5.0, 160.0 + 1e-9, 2.5)
    lanes = [p.with_(T_CS=p.T_CS * x / T0, T_SC=p.T_SC * x / T0) for x in T] + [p]
    _, x, n = _run(lanes, config)
    freq = np.array([cycle_stats(x[-n:, 0, j])["freq"] for j in range(len(lanes))])
    f = freq[:-1]
    on = np.nonzero(f > 0)[0]
    rises = [i for i in range(1, len(f)) if f[i - 1] > 0 and f[i] - f[i - 1] > 1.0]
    first = rises[0] if rises else len(f)
    fall = float(f[on[0]] - f[on[0]:first].min()) if len(on) and on[0] < first else 0.0
    return {"frequency": _curve(T, f),
            "features": _table({"rises": len(rises), "fall_before_first_rise": fall, "freq_at_table1_delays": freq[-1]})}


def fig6c(config: dict, seed: int) -> dict:
    """Fig. 6C. We didn't find the product w_GS w_SG used there (Models, effect of delay); this
    takes the feedback set's, our choice."""
    p, tau = feedback(config["assignment"]), 16.0  # Models, effect of delay: tau = 16 ms
    T = np.arange(2.0, 160.0 + 1e-9, 1.0)
    w, freq = np.array([reduced_boundary(x, p.w_GS * p.w_SG, tau) for x in T]).T
    unstable = w < 2.0  # Fig. 6C: w_SS = 2
    agree = []
    for x in (10.0, 30.0, 50.0, 70.0, 90.0, 110.0, 130.0, 150.0):
        b = reduced_boundary(x, p.w_GS * p.w_SG, tau)[0]
        for factor, grows in ((0.93, False), (1.07, True)):
            s = reduced_simulate(x, factor * b, p.w_GS, p.w_SG, tau, 1500.0)[1]
            agree.append((np.ptp(s[-3000:]) > np.ptp(s[5000:8000])) == grows)
    return {"boundary": _curve(T, w), "boundary_frequency": _curve(T, freq),
            "features": _table({"switches_at_2": int(np.sum(unstable[1:] != unstable[:-1])),
                                "simulation_agrees": float(np.mean(agree))})}


def refit(config: dict, seed: int) -> dict:
    """Fig. 4, from our rerun of the fit."""
    from adapters.pavlides2015_fit import refit_features

    return {"features": _table(refit_features(config, seed))}
