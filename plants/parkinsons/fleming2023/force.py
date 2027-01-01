"""Muscle force from motoneuron spike times (Fleming, Senneff & Lowery 2023, §2.3.3, Eq. 11-12).

Each spike of unit i adds a twitch g P_i (t/T_i) exp(1 - t/T_i); the force is the sum over units.
The gain g depends on the interval since the unit's previous spike.
Times in ms, forces in mN. Written from the paper only (CC BY 4.0).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

N_UNITS = 100                       # §2.3.2
CONTRACTION_TIME_MS = (90.0, 30.4)  # §2.3.3, first and last recruited unit
PEAK_FORCE_MN = (1.0, 95.5)         # §2.3.3
GAIN_SWITCH = 0.4                   # Eq. (12), on T_i / interval

# A twitch is dropped after this many contraction times, where it's below 2e-7 of its peak.
_TWITCH_END = 20.0


def unit_properties(n: int = N_UNITS) -> tuple[np.ndarray, np.ndarray]:
    """Contraction times (ms) and peak forces (mN), exponential in the unit's index."""
    x = np.arange(n) / max(n - 1, 1)
    (t0, t1), (p0, p1) = CONTRACTION_TIME_MS, PEAK_FORCE_MN
    return t0 * (t1 / t0) ** x, p0 * (p1 / p0) ** x


def force_gain(interval_ms, contraction_ms) -> np.ndarray:
    """Eq. (12). An infinite interval (a first spike) gives 1."""
    nipi = np.asarray(interval_ms, dtype=float) / contraction_ms
    if np.any(nipi <= 0):
        raise ValueError("interpulse intervals must be positive")
    fast = 1.0 / nipi > GAIN_SWITCH
    safe = np.where(fast, nipi, 1.0)
    return np.where(fast, safe * -np.expm1(-2.0 / safe ** 3), 1.0)


def twitch(t_ms, contraction_ms: float, peak_mN: float) -> np.ndarray:
    """Eq. (11) with gain 1, for time since the spike; 0 before it."""
    s = np.maximum(np.asarray(t_ms, dtype=float), 0.0) / contraction_ms
    return peak_mN * s * np.exp(1.0 - s)


def muscle_force(spikes_ms: Sequence[np.ndarray], t_ms: np.ndarray) -> np.ndarray:
    """Total force (mN) at the increasing times `t_ms`, from one array of spike times per unit,
    first recruited unit first."""
    t_ms = np.asarray(t_ms, dtype=float)
    out = np.zeros(len(t_ms))
    for spikes, T, P in zip(spikes_ms, *unit_properties(len(spikes_ms)), strict=True):
        spikes = np.asarray(spikes, dtype=float)
        if not len(spikes):
            continue
        gains = force_gain(np.diff(spikes, prepend=-np.inf), T)
        lo = np.searchsorted(t_ms, spikes)
        hi = np.searchsorted(t_ms, spikes + _TWITCH_END * T)
        for s, g, a, b in zip(spikes, gains, lo, hi):
            out[a:b] += g * twitch(t_ms[a:b] - s, T, P)
    return out
