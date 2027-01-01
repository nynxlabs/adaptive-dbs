"""Varying beta: do controllers with fixed settings keep up when the circuit's beta level changes?

**Our own study, not a replication of any paper** (``extras/fleming2020/twin/studies/varying-beta.md``). It pairs our rebuilds of
published controllers with the Fleming 2020 circuit and changes the cortical bias (nA) during the run. This module holds the protocol
(arms, controllers) and the scores; the plant side is ``extras/fleming2020/twin/studies/varying_beta.py`` (GPU
twin) and ``extras/fleming2020/varying_beta_neuron.py`` (NEURON). Every controller setting is one its own
module already uses; none is tuned here.

Beta is the plant's end-of-call ARV in uV, one value per 20 ms call; times are s from the first call.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from adapters.scenarios.biswas2024 import (
    LABELS as BISWAS_LABELS,
)
from adapters.scenarios.biswas2024 import TARGET_UV
from adapters.scenarios.biswas2024 import make_controller as make_biswas
from controllers.parkinsons.fleming2020selftuning import SelfTuningController

PERIOD_S, DURATION_S = 0.02, 60.0
Z_KOHM, OPEN_LOOP_MA, TO_UV = 0.5, 2.5, 1000.0
SCRIPT_NA, LOW_NA, MID_NA = 0.245, 0.225, 0.230
RISE_S, FALL_S = 10.0, 30.0                  # the step arm's two changes
RISE_W, HIGH_W, END_W, CHANGED_W = (10.0, 20.0), (20.0, 30.0), (50.0, 60.0), (10.0, 60.0)   # scoring windows
SLOW = "dual_lif_slow"                       # sensitivity: tau_m 10 s, a 0.5 mA/s ramp
LABELS = (*BISWAS_LABELS, "self_tuning", SLOW)
ARMS = ("step", "drift", "low", "mid", "high")
FIXED = {"low": LOW_NA, "mid": MID_NA, "high": SCRIPT_NA}


def bias_at(arm: str, t: float) -> float:
    """Cortical bias (nA) for the call at ``t``, held for its 20 ms."""
    if arm in FIXED:
        return FIXED[arm]
    if arm == "step":
        return SCRIPT_NA if RISE_S - 1e-9 <= t < FALL_S - 1e-9 else LOW_NA
    if arm == "drift":  # up over 25 s, down over 25 s, then low
        return LOW_NA + (SCRIPT_NA - LOW_NA) * max(0.0, 1.0 - abs(t - 25.0) / 25.0)
    raise ValueError(f"unknown arm {arm!r}")


def bias_steps(arm: str, duration_s: float = DURATION_S) -> list[tuple[int, float]]:
    """(call, bias) wherever the bias changes, from call 0."""
    out: list[tuple[int, float]] = []
    for k in range(int(round(duration_s / PERIOD_S))):
        b = bias_at(arm, k * PERIOD_S)
        if not out or b != out[-1][1]:
            out.append((k, b))
    return out


def make_controller(label: str):
    """A controller by label, reading the ARV in mV and commanding mA (0..3; open loop 2.5)."""
    if label == "self_tuning":
        return SelfTuningController.self_tuning(TARGET_UV, units="mV", to_uV=TO_UV)
    cfg = {"to_uV": TO_UV, "signal_units": "mV", "variants": {SLOW: {"base": "dual_lif", "tau_m_s": 10.0}}}
    return make_biswas(label, cfg)


# ---------------------------------------------------------------- scores


def window(x: np.ndarray, w: tuple[float, float]) -> np.ndarray:
    a, b = (int(round(t / PERIOD_S)) for t in w)
    if len(x) < b:
        raise ValueError(f"the run ends before {w[1]} s")
    return x[a:b]


def above_pct(beta_uV: np.ndarray) -> float:
    return 100.0 * float(np.mean(beta_uV > TARGET_UV))


def power_pct(amp: np.ndarray) -> float:
    """Power as % of open loop's (a constant 2.5 mA)."""
    return 100.0 * float(np.mean(np.asarray(amp) ** 2)) / OPEN_LOOP_MA ** 2


def trailing(x: np.ndarray, seconds: float = 1.0) -> np.ndarray:
    """Mean of the last ``seconds`` at each call (NaN until there are enough)."""
    n = int(round(seconds / PERIOD_S))
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    out = np.full(len(x), np.nan)
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def recovery_s(beta_uV: np.ndarray, line_uV: float) -> float:
    """From the rise until the 1 s trailing mean is back at or under ``line_uV``: 0 if it isn't over the line
    within 5 s of the rise, inf if it isn't back by the fall."""
    a, b, n5 = (int(round(t / PERIOD_S)) for t in (RISE_S, FALL_S, 5.0))
    over = trailing(beta_uV)[a:b] > line_uV
    if not over[:n5].any():
        return 0.0
    first = int(np.argmax(over))
    back = np.flatnonzero(~over[first:])
    return float((first + back[0] + 1) * PERIOD_S) if back.size else math.inf


def turn_down_s(amp: np.ndarray) -> float:
    """From the fall until the 1 s trailing power is at most half its HIGH-window mean (inf: not by the end)."""
    a = int(round(FALL_S / PERIOD_S))
    half = 0.5 * float(np.mean(window(np.asarray(amp), HIGH_W) ** 2))
    if half == 0:
        return math.nan
    back = np.flatnonzero(trailing(np.asarray(amp) ** 2)[a:] <= half)
    return float((back[0] + 1) * PERIOD_S) if back.size else math.inf


def first_down_s(amp: np.ndarray, line_mA: float = 0.4) -> float:
    """From the fall until the first 1 s mean of the current, lying wholly after the fall, at or under ``line_mA`` (inf:
    not by the end). The current may climb again later."""
    a, n = (int(round(t / PERIOD_S)) for t in (FALL_S, 1.0))
    down = np.flatnonzero(trailing(np.asarray(amp))[a + n - 1:] <= line_mA)
    return float((n + down[0]) * PERIOD_S) if down.size else math.inf


def t_interval(x: Sequence[float], level: float = 0.90) -> tuple[float, float, float]:
    """(mean, low, high) of a two-sided t interval over seeds."""
    from scipy import stats

    v = np.asarray(x, float)
    if v.size < 2 or not np.isfinite(v).all():
        raise ValueError("an interval needs 2+ finite values")
    h = float(stats.t.ppf(0.5 + level / 2, v.size - 1)) * float(v.std(ddof=1)) / math.sqrt(v.size)
    return float(v.mean()), float(v.mean()) - h, float(v.mean()) + h


def at_most(x: Sequence[float], limit: float) -> dict:
    """Pass when the whole 90 % interval is at or under ``limit``, fail when it's all over it."""
    m, lo, hi = t_interval(x)
    return {"mean": m, "lo": lo, "hi": hi, "limit": limit,
            "verdict": "pass" if hi <= limit else "fail" if lo > limit else "undecided"}


Runs = Mapping[tuple[str, str, int], tuple[np.ndarray, np.ndarray]]   # (arm, label, seed) -> (amp mA, beta uV)


def summary(x: Sequence[float]) -> dict:
    v = [float(e) for e in x]
    a = np.array(v)
    ok = np.isfinite(a).all()
    return {"mean": float(a.mean()) if ok else None, "sd": float(a.std(ddof=1)) if ok and a.size > 1 else None,
            "median": float(np.median(a)), "values": v}


def score(runs: Runs, saved: Runs | None = None) -> dict:
    """Every number of the design for the arms and controllers in ``runs``. ``saved``: earlier fixed-level runs
    (arms low, mid, high), used for the fixed levels where ``runs`` has none."""
    seeds: dict[tuple[str, str], list[int]] = {}
    for arm, lab, s in sorted(runs):
        seeds.setdefault((arm, lab), []).append(s)
    out: dict = {"cells": {}, "A": {}, "B": {}, "fixed_levels": {}, "against_self_tuning": {}}
    for (arm, lab), ss in seeds.items():
        cell: dict = {"seeds": ss}
        for name, w in (("rise", RISE_W), ("high", HIGH_W), ("end", END_W)):
            cell[f"above_{name}"] = summary([above_pct(window(runs[arm, lab, s][1], w)) for s in ss])
            cell[f"power_{name}"] = summary([power_pct(window(runs[arm, lab, s][0], w)) for s in ss])
        out["cells"][f"{arm}/{lab}"] = cell
        if arm != "step" or lab in ("off", "open_loop"):
            continue
        amp_beta = {s: runs[arm, lab, s] for s in ss}
        cell["turn_down_s"] = summary([turn_down_s(amp_beta[s][0]) for s in ss])
        out["B"][lab] = at_most([power_pct(window(a, END_W)) - 0.5 * power_pct(window(a, HIGH_W))
                                 for a, _ in amp_beta.values()], 0.0)
        whole = {s: _whole(runs, lab, s) for s in ss}
        for k in ("above", "power"):
            cell[f"whole_{k}"] = summary([whole[s][k] for s in ss])
        both = [s for s in ss if ("high", lab, s) in runs]
        if both:
            out["A"][lab] = at_most([above_pct(window(runs["step", lab, s][1], HIGH_W))
                                     - above_pct(window(runs["high", lab, s][1], HIGH_W)) for s in both], 10.0)
            line = max(TARGET_UV, 1.1 * float(np.mean([window(runs["high", lab, s][1], HIGH_W).mean() for s in both])))
            cell["recovery_line_uV"] = line
            cell["recovery_s"] = summary([recovery_s(amp_beta[s][1], line) for s in ss])
        if lab != "self_tuning" and ("step", "self_tuning") in seeds:
            pair = [(whole[s], _whole(runs, "self_tuning", s)) for s in ss if ("step", "self_tuning", s) in runs]
            out["against_self_tuning"][lab] = {k: _different([x[k] - y[k] for x, y in pair], limit)
                                               for k, limit in (("above", 5.0), ("power", 5.0))}
    fixed = {k: v for k, v in (saved or {}).items() if k[0] in FIXED}
    for lab in LABELS:
        src = runs if ("low", lab) in seeds and ("mid", lab) in seeds else fixed
        got = {arm: {s: v for (a, c, s), v in src.items() if a == arm and c == lab} for arm in FIXED}
        common = sorted(set(got["low"]) & set(got["mid"]) & set(got["high"]))
        if lab == "open_loop" or not common:
            continue
        ab = {arm: [above_pct(window(got[arm][s][1], HIGH_W)) for s in common] for arm in FIXED}
        pw = {arm: [power_pct(window(got[arm][s][0], HIGH_W)) for s in common] for arm in FIXED}
        row = {"seeds": common, "from": "this study" if src is runs else "saved runs (known before this study)",
               "above": {a: summary(x) for a, x in ab.items()}, "power": {a: summary(x) for a, x in pw.items()}}
        if lab != "off":
            row["A"] = at_most([m - h for m, h in zip(ab["mid"], ab["high"])], 10.0)
            row["B"] = at_most([lo - 0.5 * h for lo, h in zip(pw["low"], pw["high"])], 0.0)
        out["fixed_levels"][lab] = row
    return out


def _whole(runs: Runs, lab: str, s: int) -> dict[str, float]:
    """The step arm from the rise to the end, one seed."""
    amp, beta = (window(x, CHANGED_W) for x in runs["step", lab, s])
    return {"above": above_pct(beta), "power": power_pct(amp)}


def _different(d: Sequence[float], limit: float) -> dict:
    m, lo, hi = t_interval(d)
    return {"mean": m, "lo": lo, "hi": hi, "different": bool((lo > 0 or hi < 0) and abs(m) > limit)}
