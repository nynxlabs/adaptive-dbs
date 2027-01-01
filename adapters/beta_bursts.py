"""Beta bursts as Tinkhauser et al. 2017 (Brain 140:1053, CC BY) count them.

This is an analysis of a recorded beta amplitude, not a control law: their adaptive DBS is Little et
al.'s single threshold (`controllers/parkinsons/little2013`).

- the beta amplitude (filtered, rectified, 400 ms moving average), at 200 Hz;
- the slow baseline removed (a 20 s constant). We didn't find its exact form: `dc_correct` subtracts a
  moving mean, and its window is the caller's to set;
- one threshold for all conditions: the mean of each one's own percentile (`common_threshold`);
  percentiles 55 to 90 in steps of 5, the 75th the main one;
- a burst lasts from crossing above the threshold to falling below it; shorter than 100 ms is left
  out; nine duration windows of 100 ms, the last one open.

Ours: bursts cut by either end of the recording have no known duration and are left out.
licenses.yaml: `core`; facts from `paper.tinkhauser2017`.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

RATE_HZ = 200.0
PERCENTILES = (55, 60, 65, 70, 75, 80, 85, 90)
MAIN_PERCENTILE = 75
MIN_BURST_S = 0.1
WINDOW_EDGES_S = tuple(round(0.1 * i, 1) for i in range(1, 10)) + (np.inf,)   # nine windows


def dc_correct(amplitude: np.ndarray, rate_hz: float, window_s: float) -> np.ndarray:
    """`amplitude` minus its centred moving mean over `window_s` (shorter at the ends)."""
    x = np.asarray(amplitude, dtype=float)
    h = int(round(window_s * rate_hz / 2))
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    a, b = np.maximum(i - h, 0), np.minimum(i + h + 1, len(x))
    return x - (c[b] - c[a]) / (b - a)


def common_threshold(conditions: Sequence[np.ndarray], percentile: float) -> float:
    """The mean over conditions of each condition's own `percentile` amplitude."""
    if not len(conditions):
        raise ValueError("need at least one condition")
    return float(np.mean([np.percentile(c, percentile) for c in conditions]))


@dataclass(frozen=True)
class Bursts:
    durations_s: np.ndarray    # complete bursts of at least MIN_BURST_S
    peak: np.ndarray           # the largest amplitude in each
    recording_s: float

    @property
    def rate_per_s(self) -> float:
        return len(self.durations_s) / self.recording_s

    @property
    def mean_duration_s(self) -> float:
        return float(self.durations_s.mean()) if len(self.durations_s) else float("nan")

    def histogram_pct(self) -> np.ndarray:
        """% of bursts in each of the nine duration windows (NaN if there are none)."""
        n = len(self.durations_s)
        # 1e-9: a duration on an edge belongs to the window it opens, whatever its rounding
        idx = np.searchsorted(WINDOW_EDGES_S, self.durations_s + 1e-9, side="right") - 1
        counts = np.bincount(idx, minlength=9)[:9]
        return 100.0 * counts / n if n else np.full(9, np.nan)


def find_bursts(amplitude: np.ndarray, rate_hz: float, threshold: float) -> Bursts:
    x = np.asarray(amplitude, dtype=float)
    above = x > threshold
    d = np.diff(above.astype(int))
    starts, ends = np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1
    if len(ends) and (not len(starts) or ends[0] < starts[0]):   # already above at the start
        ends = ends[1:]
    starts = starts[:len(ends)]                                    # still above at the end
    dur = (ends - starts) / rate_hz
    keep = dur >= MIN_BURST_S - 1e-9
    peak = np.array([x[a:b].max() for a, b in zip(starts[keep], ends[keep], strict=True)])
    return Bursts(dur[keep], peak, len(x) / rate_hz)
