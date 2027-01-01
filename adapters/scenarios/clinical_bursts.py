"""The clinical adaptive-DBS rules (`clinical_rules.py`) when beta comes and goes: does a rule remove
more beta than **both** a constant amplitude of the same power and its own amplitudes played blind?

`clinical_rules.py` reads the constant of the same power from a curve through a few amplitudes, which
was up to 10 points off where the circuit's response is steep. Here nothing is read from a curve: the
rules run first, then each seed gets a constant with the power its rule delivered (`matched_mA`) and,
as the blind replay, the amplitudes the rule chose on another seed with another burst signal.

We ran a third rule in the same study. It isn't published yet, so it isn't here.

`score` gives the paired differences and `verdict` reads them. Seeds that share a burst signal are averaged
first, so the unit of every interval is a signal. Plant-free; written for the Fleming 2020 circuit's GPU
twin (`extras/fleming2020/twin/studies/clinical_bursts.py`). licenses.yaml: `core`.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from adapters.scenarios.clinical_rules import MAIN_RULES, RULES_RUN, _ci

PERIOD_S = 0.02
OPEN_LOOP_MA = 2.5
SCORED_S = (8.0, 30.0)                      # ours: the dual threshold needs 6-8 s to climb from Vmin
WINDOWS_S = ((8.0, 22.0), (22.0, 30.0))     # described only: the circuit's striatal input ends at 22 s
MARGIN = 3.0                                # points of beta suppression, ours
LEVEL = 1 - 0.05 / RULES_RUN                # three rules were tested, one of them not published yet
RIVALS = ("constant", "replay")
LABELS = ("off", *MAIN_RULES, *(f"{v}_{r}" for r in MAIN_RULES for v in RIVALS))


def _cut(window: Sequence[float]) -> slice:
    return slice(*(int(round(t / PERIOD_S)) for t in window))


def power(amplitude: np.ndarray, pulses: np.ndarray, window: Sequence[float] = SCORED_S) -> float:
    """Mean squared amplitude over the pulses delivered in `window`, mA^2. `pulses`: how much of a pulse
    train each control period holds (at 130 Hz and 20 ms, two or three pulses)."""
    c = _cut(window)
    return float(np.sum(pulses[c] * np.asarray(amplitude)[c] ** 2) / np.sum(pulses[c]))


def matched_mA(amplitude: np.ndarray, pulses: np.ndarray) -> float:
    """The constant amplitude with the same power as `amplitude` over the scored seconds."""
    return math.sqrt(power(amplitude, pulses))


def verdict(against: Mapping[str, Mapping]) -> dict:
    """One rule's answer from its two paired differences ({rival: `_ci` at `LEVEL`}).

    better: at least `MARGIN` points above both rivals on average, and both intervals above 0.
    worse: the whole interval below 0 against either one. Anything else is unclear.
    `can_not_be_3_better`: the rivals the interval rules a gain of `MARGIN` out for (a note, not a verdict)."""
    ci = f"ci{100 * LEVEL:.3g}"
    below = [r for r in RIVALS if against[r][ci][1] < 0]
    if below:
        word = "worse"
    elif all(against[r]["mean"] >= MARGIN and against[r][ci][0] > 0 for r in RIVALS):
        word = "better"
    else:
        word = "unclear"
    return {"verdict": word, "worse_than": below,
            "can_not_be_3_better": [r for r in RIVALS if against[r][ci][1] < MARGIN]}


def score(recs: Mapping[tuple[str, int], Mapping], signal: Mapping[int, int], pulses: np.ndarray,
          high: Mapping[int, np.ndarray]) -> dict:
    """`recs`: {(label, seed): record} for every label in `LABELS` and every seed. `signal`: the burst signal
    of each seed. `high`: per seed, whether the drive was up in the stretch each beta reading covers."""
    seeds = sorted(signal)
    if set(recs) != {(c, s) for c in LABELS for s in seeds}:
        raise ValueError("every condition is needed on every seed")
    if not all(np.isfinite(r[k]).all() for r in recs.values() for k in ("beta_arv", "amplitude")):
        raise ValueError("a run holds values that aren't numbers")
    n = len(pulses)
    signals = sorted(set(signal.values()))

    def by_signal(x: Mapping[int, float]) -> np.ndarray:
        return np.array([np.mean([x[s] for s in seeds if signal[s] == g]) for g in signals])

    def inside(window):
        keep = np.zeros(n, bool)
        keep[_cut(window)] = True
        return keep

    whole = inside(SCORED_S)
    parts = {"whole": lambda s: whole, "bursts": lambda s: whole & high[s], "gaps": lambda s: whole & ~high[s],
             **{f"{a:g}-{b:g}s": (lambda s, w=(a, b): inside(w)) for a, b in WINDOWS_S}}
    supp = {p: {c: {s: 100.0 * (1.0 - float(np.mean(recs[c, s]["beta_arv"][keep(s)]))
                                / float(np.mean(recs["off", s]["beta_arv"][keep(s)]))) for s in seeds}
                for c in LABELS} for p, keep in parts.items()}
    pct = {c: {s: 100.0 * power(recs[c, s]["amplitude"], pulses) / OPEN_LOOP_MA ** 2 for s in seeds} for c in LABELS}

    def difference(x, a, b):
        d = by_signal({s: x[a][s] - x[b][s] for s in seeds})
        return {**_ci(d), **_ci(d, LEVEL)}

    out = {"seeds": seeds, "signals": signals, "rules": {},
           "suppression_pct": {c: {p: _ci(by_signal(v[c])) for p, v in supp.items()} for c in LABELS if c != "off"},
           "power_pct": {c: _ci(by_signal(pct[c])) for c in LABELS if c != "off"},
           "per_seed": {c: {str(s): {"suppression_pct": supp["whole"][c][s], "power_pct": pct[c][s]} for s in seeds}
                        for c in LABELS}}
    for rule in MAIN_RULES:
        diff = {v: {p: difference(x, rule, f"{v}_{rule}") for p, x in supp.items()} for v in RIVALS}
        amp = np.stack([recs[rule, s]["amplitude"][whole] for s in seeds])
        out["rules"][rule] = {
            **verdict({v: diff[v]["whole"] for v in RIVALS}), "minus": diff,
            "replay_minus_constant": difference(supp["whole"], f"replay_{rule}", f"constant_{rule}"),
            "power_minus": {v: difference(pct, rule, f"{v}_{rule}") for v in RIVALS},
            "time_on": float(np.mean(amp > 0)), "amplitude_mean": float(amp.mean()),
            "amplitude_sd": float(amp.std(axis=1).mean()),
            "amplitude_travel_per_s": float(np.abs(np.diff(amp, axis=1)).mean() / PERIOD_S)}
    return out
