"""The paper's measures (Methods, "Spectral and synchronization analysis"), all from the spikes per
1 ms bin of a population."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, welch

BETA, GAMMA = (12.0, 30.0), (30.0, 150.0)
FS = 1000.0


def psd(activity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Welch, 2000 ms windows, 50% overlap; the Hann window and mean removal are our choice."""
    return welch(activity, fs=FS, window="hann", nperseg=2000, noverlap=1000)


def _band(f: np.ndarray, p: np.ndarray, band: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    m = (f >= band[0]) & (f <= band[1])
    return f[m], p[m]


def binomial_level(activity: np.ndarray, n: int) -> float:
    """Q(N, v0) of Eq. 10-11: the flat spectrum of independent binomial draws with the same mean.
    Its expected value, 2 N v0 (1 - v0) / fs one-sided, where the paper draws at random."""
    v0 = float(np.mean(activity)) / n
    return 2.0 * n * v0 * (1.0 - v0) / FS


def band_power(activity: np.ndarray, n: int, band: tuple[float, float], corrected: bool = True) -> float:
    """Eq. 9, minus Eq. 10's bias."""
    f, p = _band(*psd(activity), band)
    mean = float(np.trapezoid(p, f) / (band[1] - band[0]))
    return mean - binomial_level(activity, n) if corrected else mean


def normalized_band_power(activity: np.ndarray, band: tuple[float, float]) -> float:
    """Eq. 9 on the spectrum divided by its total power, as in the captions of Fig. 1D and 2."""
    f, p = psd(activity)
    fb, pb = _band(f, p / np.trapezoid(p, f), band)
    return float(np.trapezoid(pb, fb) / (band[1] - band[0]))


def mean_frequency(activity: np.ndarray, band: tuple[float, float] = BETA) -> float:
    """Eq. 12: the spectral centroid of the band."""
    f, p = _band(*psd(activity), band)
    return float(np.trapezoid(f * p, f) / np.trapezoid(p, f))


def beta_phase(activity: np.ndarray, order: int = 2) -> np.ndarray:
    """Eq. 14: band-pass 11-31 Hz, then the Hilbert phase. The filter is our choice: a
    Butterworth of this order, run both ways so it adds no phase of its own."""
    sos = butter(order, (11.0, 31.0), btype="bandpass", fs=FS, output="sos")
    return np.angle(hilbert(sosfiltfilt(sos, activity - np.mean(activity))))


def plv(a: np.ndarray, b: np.ndarray, order: int = 2) -> float:
    """Eq. 13."""
    return float(np.abs(np.mean(np.exp(1j * (beta_phase(a, order) - beta_phase(b, order))))))


def rate_hz(activity: np.ndarray, n: int) -> float:
    return float(np.mean(activity) * FS / n)


def threshold(fractions, power, ceiling: float) -> float:
    """The smallest tested fraction from which `power` stays at or below `ceiling` at every larger one
    too (Fig. 4B: intensities above the boundary "maintained beta power at or below the healthy
    level"); nan if there is none."""
    ok = np.asarray(power, dtype=float) <= ceiling
    order = np.argsort(fractions)
    best = float("nan")
    for i in order[::-1]:
        if not ok[i]:
            break
        best = float(np.asarray(fractions, dtype=float)[i])
    return best
