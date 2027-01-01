"""Measures of the mean field: period, cycle heights, suppression coefficient, supplied energy."""
from __future__ import annotations

import numpy as np


def cycle_starts(x: np.ndarray) -> np.ndarray:
    """Upward crossings of the mean, in samples (interpolated). A crossing counts once the signal
    has been half a standard deviation below the mean since the last one, so jitter isn't counted
    (our choice)."""
    d = np.asarray(x, dtype=float) - np.mean(x)
    low = -0.5 * d.std()
    out, armed = [], False
    for i in range(1, len(d)):
        armed = armed or d[i - 1] < low
        if armed and d[i - 1] < 0 <= d[i]:
            out.append(i - 1 + d[i - 1] / (d[i - 1] - d[i]))
            armed = False
    return np.array(out)


def period_steps(x: np.ndarray) -> float:
    """Mean time between cycle starts, in samples; nan with fewer than two."""
    c = cycle_starts(x)
    return float(np.diff(c).mean()) if len(c) > 1 else float("nan")


def cycle_height_sd(x: np.ndarray) -> float:
    """Standard deviation of the cycles' maxima over that of the signal: 0 for a periodic signal,
    larger the more its cycles differ."""
    c = np.ceil(cycle_starts(x)).astype(int)
    if len(c) < 3:
        return float("nan")
    return float(np.std([np.max(x[a:b]) for a, b in zip(c[:-1], c[1:])]) / np.std(x))


def suppression(before: np.ndarray, during: np.ndarray) -> float:
    """S = std[X uncontrolled] / std[X controlled] (III.C)."""
    return float(np.std(before) / np.std(during))


def energy(amplitudes: np.ndarray, interval: int) -> float:
    """Eq. (3): sum |A_n| / (N_s Delta), Delta in integration steps."""
    a = np.asarray(amplitudes, dtype=float)
    return float(np.abs(a).sum() / (len(a) * interval))
