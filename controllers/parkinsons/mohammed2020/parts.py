"""The parts of Mohammed, Bayford & Demosthenous (2020) that we've built so far.

Front Neurosci 14:499 (CC BY 4.0): a state estimator reads Parkinson's severity (0 to 1) from two
LFP bands, and a fuzzy controller steps the stimulation frequency. **This is not a plant or a
working controller**: nothing here closes the loop. The README says what's missing.
"""
from __future__ import annotations

import math

import numpy as np

EPOCH_S = 2.0          # Feature Extraction: 2 s epochs, half overlapping
EPOCH_OVERLAP = 0.5
# Feature Extraction: 16 bands, 0 to 5, 3 to 8, ... 45 to 50 Hz
BANDS_HZ = tuple((lo, lo + 5) for lo in range(0, 46, 3))

STIM_RANGE_HZ = (0.0, 180.0)      # Stimulation Parameters
HEADROOM_HZ = 90.0                # Stimulation Parameters: the filter's full range is 0 to 90 Hz
# Latency: the non-PD state interval each controller should settle in
TARGET_STATE = {"svm": (0.15, 0.35), "gmm": (1e-8, 0.1)}


def _table(rows: str) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(r.split()) for r in rows.strip().splitlines())


# Tables 1 and 2: subscript of the output set (change in stimulation frequency). Rows: state set, 0
# (healthy) upward. Columns: change-in-state set, -4 to 4. We haven't found how "-0" and "0" differ,
# so they stay strings.
RULES_SVM = _table("""
-3 -3 -2 -2 -1 -1 -0 -0 1
-2 -2 -1 -1 -1 -0 0 1 1
-2 -1 -1 -0 -0 -0 1 1 1
-1 -1 0 0 0 1 1 2 2
0 0 0 0 1 1 2 2 2
0 0 0 1 1 2 2 3 3
0 1 1 1 2 2 3 3 3
1 1 1 1 2 2 2 3 3
1 1 1 2 2 2 3 3 3
1 1 2 2 2 3 3 3 3
1 2 2 2 2 3 3 3 3
""")
RULES_GMM = _table("""
-3 -3 -2 -1 -1 -1 -0 -0 1
-2 -2 -1 -1 -1 -0 0 1 1
-2 -1 -1 -0 -0 -0 1 1 2
-1 -1 0 0 0 1 1 2 2
0 0 0 1 1 1 2 2 2
0 0 1 1 2 2 2 2 3
1 1 1 2 2 2 3 3 3
1 1 2 2 2 3 3 3 3
""")


def premise_certainty(state: np.ndarray, change: np.ndarray) -> np.ndarray:
    """Certainty of every rule: the minimum of its two input certainties (Inference Mechanism).

    `state` and `change` hold each input's certainty in each of its fuzzy sets. Returns an array
    shaped like the rule table. Turning these into one frequency isn't built.
    """
    return np.minimum.outer(np.asarray(state, float), np.asarray(change, float))


def band_gain(frequency_hz: float, cv_ratio: float) -> float:
    """Modulating network's magnitude in one band: 1 at 0 Hz, linear to `cv_ratio` at 90 Hz.

    `cv_ratio` is CV_NPD / CV_PD for that band, the signal's coefficient of variation outside and
    during a Parkinson's period. We didn't find its values, or the effect above 90 Hz, so the first is
    required and the second is refused.
    """
    if not 0.0 <= frequency_hz <= HEADROOM_HZ:
        raise ValueError(f"we only have the effect for 0 to 90 Hz, not {frequency_hz}")
    if cv_ratio <= 0:
        raise ValueError("cv_ratio must be positive")
    return 1.0 + (cv_ratio - 1.0) * frequency_hz / HEADROOM_HZ


def in_target(state: float, estimator: str) -> bool:
    """Whether a state lies in the non-PD interval for "svm" or "gmm" (Latency)."""
    lo, hi = TARGET_STATE[estimator]
    return lo <= state <= hi


def mcc(tp: int, fp: int, fn: int, tn: int) -> float:
    """Matthews correlation coefficient (Eq. 5). Undefined, so an error, if a margin is empty."""
    tp, fp, fn, tn = int(tp), int(fp), int(fn), int(tn)     # numpy counts would overflow in the product
    d = (tp + fn) * (tp + fp) * (tn + fp) * (tn + fn)
    if d == 0:
        raise ValueError("MCC needs both classes present and both predicted")
    return (tp * tn - fp * fn) / math.sqrt(d)


def wce(tp: int, fp: int, fn: int, tn: int) -> float:
    """Weighted classification error (Eq. 6): the mean of the false-positive and -negative rates."""
    if fp + tn == 0 or tp + fn == 0:
        raise ValueError("WCE needs both classes present")
    return 0.5 * (fp / (fp + tn) + fn / (tp + fn))


def nop(additions: int, multiplications: int, resolution_bits: int) -> int:
    """Number of operations (Eq. 7), from 1-bit additions and multiplications."""
    return additions + resolution_bits * multiplications
