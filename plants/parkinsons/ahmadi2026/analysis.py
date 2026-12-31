"""The paper's measures (Secs. 2.4, 2.5). Activity comes in 1 ms bins (Sec. 2.5.4 samples it at 1000 Hz).

`Peaks` is our rule for finding the population peaks; we didn't find one in the paper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, welch

from . import params as p


def counts(spikes: np.ndarray, n_ms: int, cells: tuple[int, int]) -> np.ndarray:
    """Spikes per 1 ms bin of the cells lo <= i < hi (Eq. 6 times the number of cells)."""
    mine = (spikes[:, 1] >= cells[0]) & (spikes[:, 1] < cells[1])
    return np.bincount(spikes[mine, 0] // p.STEPS_PER_MS, minlength=n_ms).astype(float)


def pff(activity: np.ndarray) -> float:
    """Population Fano factor, Eq. 7. It scales with the unit of `activity`; near 1 for a Poisson-like network only in
    spike counts. NaN without spikes."""
    mean = activity.mean()
    return float(activity.var() / mean) if mean > 0 else float("nan")


def isi_cv(spikes: np.ndarray, n_cells: int) -> np.ndarray:
    """Coefficient of variation of each cell's intervals, Eq. 8; NaN for cells with under 3 spikes."""
    out = np.full(n_cells, np.nan)
    order = np.lexsort((spikes[:, 0], spikes[:, 1]))
    for times in np.split(spikes[order], np.flatnonzero(np.diff(spikes[order, 1])) + 1):
        if len(times) >= 3:
            isi = np.diff(times[:, 0])
            out[times[0, 1]] = isi.std() / isi.mean()
    return out


def peak_hz(activity: np.ndarray, segment_ms: int) -> float:
    """Frequency of the highest point of Welch's spectrum, half-overlapping segments (Sec. 2.5.4). NaN if flat."""
    f, power = welch(activity, fs=1000.0, nperseg=segment_ms, noverlap=segment_ms // 2)
    return float(f[np.argmax(power)]) if power.max() > 0 else float("nan")


@dataclass(frozen=True)
class Peaks:
    """Ours: smooth the whole network's activity with a Gaussian (`smooth_ms` = its standard deviation) and keep maxima
    above the mean (a bump in a trough isn't a population peak) and at least `apart` cycles from a higher one."""

    smooth_ms: float
    apart: float

    def find(self, activity: np.ndarray, cycle_ms: float) -> tuple[np.ndarray, np.ndarray]:
        """Peak times (ms, the middle of a bin) and heights."""
        x = gaussian_filter1d(activity, self.smooth_ms)
        at, _ = find_peaks(x, height=x.mean(), distance=max(1.0, self.apart * cycle_ms))
        return at + 0.5, x[at]

    def next(self, activity: np.ndarray, cycle_ms: float, last_ms: float, pulse_ms: float) -> tuple[float, float]:
        """Time and height of the first peak after a pulse at `pulse_ms` that is also `apart` cycles after the peak at
        `last_ms`. NaN if there is none."""
        t, height = self.find(activity, cycle_ms)
        ok = np.flatnonzero((t > pulse_ms) & (t >= last_ms + self.apart * cycle_ms))
        return (float(t[ok[0]]), float(height[ok[0]])) if len(ok) else (float("nan"), float("nan"))


def nprc(t_last: float, t_next: float, cycle_ms: float) -> float:
    """Phase response, Eq. 4: positive when the next peak comes early."""
    return 1.0 - (t_next - t_last) / cycle_ms


def narc(a_last: float, a_next: float) -> float:
    """Amplitude response, Eq. 5."""
    return a_next / a_last - 1.0
