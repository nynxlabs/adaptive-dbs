"""The clinical adaptive-DBS rules (`clinical_rules.py`) when beta changes slowly: does a rule remove more
beta than **both** a constant amplitude of the same power and its own amplitudes played blind?

The question, the two rivals and the verdict are those of `clinical_bursts.py`; only the speed of the change
and the unit of the statistics differ. The third rule we ran isn't published yet, so it isn't here.

**Read a wider band beside this score.** On the Fleming 2020 circuit the slow drive mostly moves beta from about 26 to
about 20 Hz, and the circuit's own reading covers 21-29 Hz only (`extras/fleming2020/twin/studies/clinical_band.py`).

- **Drive:** the "beta variation" schedule of Fleming, Orlowski, Lowery & Chaillet 2020 (Front Neurosci 14:639,
  section 2.2.2): low for 10 s, then high and low in turn for 30 s each. A quarter of the seeds plays it as printed,
  the others 15, 30 or 45 s later in the cycle, so every seed sees three changes and the seeds together are
  high half the time.
- **Blind replay:** the trace comes from a seed whose drive runs 15 s ahead (half the seeds) or 15 s behind. The two
  drives are then uncorrelated. An amplitude lags its own drive, so a replay lines up a little too well with a drive
  15 s behind its own and too badly with one 15 s ahead; over the two directions that cancels.
- **Interval:** start and direction are fixed by the design, so the interval uses the spread of the seeds that share
  both (a blocked design), not the differences between those groups.

Plant-free; written for the Fleming 2020 circuit's GPU twin (`extras/fleming2020/twin/studies/clinical_slow.py`).
licenses.yaml: `core`.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from adapters.scenarios.clinical_bursts import (
    LABELS,
    LEVEL,
    OPEN_LOOP_MA,
    PERIOD_S,
    RIVALS,
    power,
    verdict,
)
from adapters.scenarios.clinical_rules import MAIN_RULES

HOLD_S, FIRST_CHANGE_S = 30.0, 10.0         # printed
STARTS_S = (0.0, 15.0, 30.0, 45.0)          # ours: how much later than printed a seed's cycle runs
SCORED_S = (8.0, 90.0)                      # the 8 s left out are the burst study's
WINDOWS_S = ((8.0, 22.0), (22.0, 90.0))     # described only: the circuit's striatal input ends at 22 s
DRIVE_RATIO = 2.0                           # DBS-off beta, high over low: under this the drive didn't work


def is_high(start: int, t: np.ndarray | float) -> np.ndarray:
    """Is the drive up at `t` seconds after the first controller call, for the start `STARTS_S[start]`?"""
    x = np.asarray(t, dtype=float) - STARTS_S[start] - FIRST_CHANGE_S
    return np.mod(np.round(x, 9), 2 * HOLD_S) < HOLD_S


def changes(start: int, duration_s: float) -> list[tuple[float, bool]]:
    """[(second, is it up from then on)] inside the run; the first is the level the run begins with, at 0."""
    first = (STARTS_S[start] + FIRST_CHANGE_S) % HOLD_S
    return [(0.0, bool(is_high(start, 0.0))),
            *((float(t), bool(is_high(start, t))) for t in np.arange(first, duration_s, HOLD_S) if t > 0)]


def starts(seeds: Sequence[int]) -> dict[int, int]:
    """{seed: index into `STARTS_S`}, in turn."""
    s = sorted(seeds)
    if len(s) % len(STARTS_S):
        raise ValueError(f"the seeds must come in multiples of {len(STARTS_S)}")
    return {x: i % len(STARTS_S) for i, x in enumerate(s)}


def donors(seeds: Sequence[int]) -> dict[int, int]:
    """{seed: the seed whose trace it plays blind}. The donor's drive is 15 s ahead for half the seeds and 15 s
    behind for the other half, and every trace is used once."""
    s, k = sorted(seeds), len(STARTS_S)
    n = len(s) // k                                 # seeds of one start
    starts(s)                                       # the check on their number
    out = {}
    for i, x in enumerate(s):
        g, m = i % k, i // k
        # starts 0 and 2 send one count of seeds forward, starts 1 and 3 the rest of n: each trace is then used once
        forward = (n + 1) // 2 if g % 2 == 0 else n // 2
        out[x] = s[m * k + (g + (1 if m < forward else -1)) % k]
    return out


def blocks(seeds: Sequence[int]) -> dict[int, tuple[int, int]]:
    """{seed: (its start, how many starts away its donor is: 1 or 3)}: what the design fixes about a seed."""
    g, after = starts(seeds), donors(seeds)
    return {s: (g[s], (g[after[s]] - g[s]) % len(STARTS_S)) for s in after}


def matched_mA(amplitude: np.ndarray, pulses: np.ndarray) -> float:
    """The constant amplitude with the same power as `amplitude` over the scored seconds."""
    return math.sqrt(power(amplitude, pulses, SCORED_S))


def blocked_ci(x: Mapping[int, float], block: Mapping[int, tuple[int, int]]) -> dict:
    """Mean over seeds, with 95% and `LEVEL` t intervals from the pooled spread inside blocks."""
    from scipy.stats import t
    groups = [np.array([x[s] for s in sorted(x) if block[s] == g]) for g in sorted(set(block.values()))]
    if min(len(g) for g in groups) < 2:
        raise ValueError("every block needs two seeds or more")
    v, df = np.concatenate(groups), sum(len(g) - 1 for g in groups)
    m, sd = float(v.mean()), math.sqrt(sum(float(((g - g.mean()) ** 2).sum()) for g in groups) / df)
    out = {"n": len(v), "df": df, "mean": m, "sd": sd}
    for level in (0.95, LEVEL):
        h = float(t.ppf((1 + level) / 2, df)) * sd / math.sqrt(len(v))
        out[f"ci{100 * level:.3g}"] = [m - h, m + h]
    return out


def score(recs: Mapping[tuple[str, int], Mapping], pulses: np.ndarray, high: Mapping[int, np.ndarray]) -> dict:
    """`recs`: {(label, seed): record} for every label in `LABELS` and every seed of `high`. `high`: per seed,
    whether the drive was up in the stretch each beta reading covers. No verdict is given if DBS-off beta
    didn't follow the drive."""
    seeds = sorted(high)
    if set(recs) != {(c, s) for c in LABELS for s in seeds}:
        raise ValueError("every condition is needed on every seed")
    if not all(np.isfinite(r[k]).all() for r in recs.values() for k in ("beta_arv", "amplitude")):
        raise ValueError("a run holds values that aren't numbers")
    n, start, block = len(pulses), starts(seeds), blocks(seeds)

    def inside(window):
        keep = np.zeros(n, bool)
        keep[slice(*(int(round(t / PERIOD_S)) for t in window))] = True
        return keep

    whole = inside(SCORED_S)
    parts = {"whole": lambda s: whole, "high": lambda s: whole & high[s], "low": lambda s: whole & ~high[s],
             **{f"{a:g}-{b:g}s": (lambda s, w=(a, b): inside(w)) for a, b in WINDOWS_S}}
    beta = {p: {c: {s: float(np.mean(recs[c, s]["beta_arv"][keep(s)])) for s in seeds} for c in LABELS}
            for p, keep in parts.items()}
    supp = {p: {c: {s: 100.0 * (1.0 - b[c][s] / b["off"][s]) for s in seeds} for c in LABELS} for p, b in beta.items()}
    pct = {p: {c: {s: 100.0 * float(np.sum((pulses * recs[c, s]["amplitude"] ** 2)[keep(s)])
                                   / np.sum(pulses[keep(s)])) / OPEN_LOOP_MA ** 2 for s in seeds} for c in LABELS}
           for p, keep in parts.items() if p in ("whole", "high", "low")}
    ratio = {s: beta["high"]["off"][s] / beta["low"]["off"][s] for s in seeds}
    works = float(np.mean(list(ratio.values()))) >= DRIVE_RATIO

    def ci(x):
        return blocked_ci(x, block)

    def difference(x, a, b):
        return ci({s: x[a][s] - x[b][s] for s in seeds})

    shown = [c for c in LABELS if c != "off"]
    out = {"seeds": seeds, "starts_s": {str(s): STARTS_S[g] for s, g in start.items()}, "donors": donors(seeds),
           "drive": {"works": works, "high_over_low": ci(ratio), "beta_high": ci(beta["high"]["off"]),
                     "beta_low": ci(beta["low"]["off"])},
           "suppression_pct": {c: {p: ci(v[c]) for p, v in supp.items()} for c in shown},
           "power_pct": {c: {p: ci(v[c]) for p, v in pct.items()} for c in shown},
           "per_seed": {c: {str(s): {"suppression_pct": supp["whole"][c][s], "power_pct": pct["whole"][c][s],
                                     "beta": beta["whole"][c][s]} for s in seeds} for c in LABELS}, "rules": {}}
    for rule in MAIN_RULES:
        diff = {v: {p: difference(x, rule, f"{v}_{rule}") for p, x in supp.items()} for v in RIVALS}
        amp = {p: np.array([recs[rule, s]["amplitude"][parts[p](s)].mean() for s in seeds]) for p in ("whole", "high", "low")}
        called = verdict({v: diff[v]["whole"] for v in RIVALS})
        out["rules"][rule] = {
            **(called if works else {"verdict": "none: beta didn't follow the drive"}), "minus": diff,
            "replay_minus_constant": difference(supp["whole"], f"replay_{rule}", f"constant_{rule}"),
            "power_minus": {v: difference(pct["whole"], rule, f"{v}_{rule}") for v in RIVALS},
            "time_on": float(np.mean([np.mean(recs[rule, s]["amplitude"][whole] > 0) for s in seeds])),
            "amplitude_mean": {p: float(a.mean()) for p, a in amp.items()}}
    return out
