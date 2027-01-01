"""The paper's measures (Methods, Data analysis; Eq. 7 and 8), from spike times in ms.

Spike trains are binned at 256 Hz. Where we had to choose, there is a keyword with our choice as
its default, and a row in the README.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

FS = 256.0
BAND = (15.0, 25.0)                                     # beta, for Eq. 8 and the phases
PHASE_BANDS = {"activation": (15.0, 25.0), "slow": (0.5, 1.5)}
WINDOW = {"activation": 128, "slow": 2048}              # samples of the Hanning window
PEAK_HZ = {"activation": 20.0, "slow": 1.0}


def trains(t_ms, cell, cells, t0_ms: float, t1_ms: float) -> np.ndarray:
    """Spike counts per 1/256 s bin of the listed cells, (cells, bins), float32."""
    cells = np.asarray(cells)
    n = int((t1_ms - t0_ms) * FS / 1000.0)
    where = np.full(max(int(cells.max(initial=0)), int(np.max(cell, initial=0))) + 1, -1)
    where[cells] = np.arange(len(cells))
    b = np.floor((np.asarray(t_ms) - t0_ms) * FS / 1000.0).astype(np.int64)
    row = where[cell]
    ok = (row >= 0) & (b >= 0) & (b < n)
    out = np.zeros((len(cells), n), np.float32)
    np.add.at(out, (row[ok], b[ok]), 1.0)
    return out


def population(t_ms, t0_ms: float, t1_ms: float) -> np.ndarray:
    """Spikes of a whole population per bin."""
    n = int((t1_ms - t0_ms) * FS / 1000.0)
    b = np.floor((np.asarray(t_ms) - t0_ms) * FS / 1000.0).astype(np.int64)
    return np.bincount(b[(b >= 0) & (b < n)], minlength=n).astype(float)


def fano(counts: np.ndarray) -> float:
    """Eq. 7: variance over mean of the population's spike count per bin; 1 for Poisson cells."""
    m = counts.mean()
    return float(counts.var() / m) if m > 0 else float("nan")


def oscillation_index(x: np.ndarray, band=BAND, window: int = 128) -> float:
    """Eq. 8: share of the power between 0 and 128 Hz that lies in `band`, from the average over the
    spectra of single cells. Each window's mean is removed first."""
    f, p = signal.welch(x, FS, window="hann", nperseg=window, noverlap=window // 2, detrend="constant", axis=-1)
    s = p.mean(axis=0)
    total = np.trapezoid(s, f)
    k = (f >= band[0]) & (f <= band[1])
    return float(np.trapezoid(s[k], f[k]) / total) if total > 0 else float("nan")


def cv_isi(t_ms, cell, cells, at_least: int = 5) -> float:
    """Mean over cells of the CV of the interspike intervals, for cells with `at_least` intervals."""
    order = np.lexsort((t_ms, cell))
    t, c = np.asarray(t_ms)[order], np.asarray(cell)[order]
    lo, hi = np.searchsorted(c, cells, "left"), np.searchsorted(c, cells, "right")
    cvs = [np.std(d) / np.mean(d) for a, b in zip(lo, hi) if b - a > at_least for d in (np.diff(t[a:b]),)]
    return float(np.mean(cvs)) if cvs else float("nan")


def significance(n_windows: int, p: float = 0.05) -> float:
    """Coherence that independent trains exceed with probability `p`, for `n_windows` windows that
    don't overlap (the usual formula of the method the paper names)."""
    return 1.0 - p ** (1.0 / (n_windows - 1)) if n_windows > 1 else float("nan")


def coherence(a: np.ndarray, b: np.ndarray, hz: float, window: int) -> tuple[float, float]:
    """(mean coherence of the pairs a[i], b[i] at `hz`, its significance level)."""
    f, c = signal.coherence(a, b, FS, window="hann", nperseg=window, noverlap=0, detrend="constant", axis=-1)
    return float(np.nanmean(c[:, np.argmin(np.abs(f - hz))])), significance(a.shape[-1] // window)


def phases(x: np.ndarray, band, order: int = 2) -> np.ndarray:
    """Instantaneous phase of each train: band-pass forwards and backwards, then Hilbert."""
    sos = signal.butter(order, band, "bandpass", fs=FS, output="sos")
    return np.angle(signal.hilbert(signal.sosfiltfilt(sos, x, axis=-1), axis=-1))


def phase_relation(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(circular mean in radians, length of the mean vector) of the differences a - b of two phases."""
    z = np.exp(1j * (a - b)).mean()
    return float(np.angle(z)), float(np.abs(z))


def pairs(rng, a, b, n: int) -> tuple[np.ndarray, np.ndarray]:
    """`n` random pairs of rows, one from each list, never a cell with itself."""
    a, b = np.asarray(a), np.asarray(b)
    if len(np.union1d(a, b)) < 2 or not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int)
    i, j = a[rng.integers(len(a), size=8 * n)], b[rng.integers(len(b), size=8 * n)]
    keep = np.flatnonzero(i != j)[:n]
    return i[keep], j[keep]
