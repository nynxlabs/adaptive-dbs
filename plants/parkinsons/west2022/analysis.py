"""The measures of West et al. 2022, on records of the six source voltages (samples, 6).

Definitions follow the Methods. Where a detail is our choice, the function says so.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from .params import BETA1_HZ, BETA2_HZ

BROAD_BETA_HZ = (14.0, 30.0)
FINGERPRINT_HZ = (2.0, 48.0)


def analytic(x: np.ndarray, rate_hz: float, band, order: int = 4) -> np.ndarray:
    """Analytic signal of the zero-phase 4th-order Butterworth band-passed record."""
    sos = butter(order, band, "bandpass", fs=rate_hz, output="sos")
    return hilbert(sosfiltfilt(sos, x - x.mean(0), axis=0), axis=0)


def welch(x: np.ndarray, rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean Hann periodogram of non-overlapping 1 s segments: (f, one-sided PSD)."""
    n = round(rate_hz)
    starts = np.arange(0, len(x) - n + 1, n)
    return epoch_spectrum(x, rate_hz, [(s, s + n) for s in starts])


def epoch_spectrum(x: np.ndarray, rate_hz: float, epochs) -> tuple[np.ndarray, np.ndarray]:
    """One-sided PSD on a 1 Hz grid, averaged over epochs in proportion to their length
    (ours: each epoch demeaned, Hann-windowed, cut in pieces of at most 1 s and zero-padded to 1 s)."""
    n = round(rate_hz)
    f = np.arange(n // 2 + 1) * rate_hz / n
    total, weight = np.zeros((len(f),) + x.shape[1:]), 0.0
    for a, b in epochs:
        for s in range(a, b, n):
            seg = x[s:min(s + n, b)]
            if len(seg) < 8:
                continue
            w = np.hanning(len(seg) + 2)[1:-1]
            w = w.reshape((-1,) + (1,) * (x.ndim - 1))
            spec = np.abs(np.fft.rfft((seg - seg.mean(0)) * w, n=n, axis=0)) ** 2
            total += len(seg) * 2 * spec / (rate_hz * (w**2).sum())
            weight += len(seg)
    if weight == 0:
        raise ValueError("no epochs")
    return f, total / weight


def band_power(f: np.ndarray, psd: np.ndarray, band) -> np.ndarray:
    keep = (f >= band[0]) & (f <= band[1])
    return psd[keep].mean(0)


def peak_hz(f: np.ndarray, psd: np.ndarray, band=(4.0, 48.0)) -> np.ndarray:
    keep = (f >= band[0]) & (f <= band[1])
    return f[keep][psd[keep].argmax(0)]


def bursts(envelope: np.ndarray, rate_hz: float, band, percentile: float = 75.0) -> list[tuple[int, int]]:
    """Runs above the percentile lasting longer than one cycle of the band's lower edge."""
    above = np.concatenate([[False], envelope > np.percentile(envelope, percentile), [False]])
    edges = np.flatnonzero(above[1:] != above[:-1]).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in edges if (b - a) / rate_hz > 1.0 / band[0]]


def mask(epochs, n: int) -> np.ndarray:
    out = np.zeros(n, bool)
    for a, b in epochs:
        out[a:b] = True
    return out


def plv(phase_a: np.ndarray, phase_b: np.ndarray) -> float:
    """Eq. 4: |mean exp(i (a - b))|."""
    return float(np.abs(np.exp(1j * (phase_a - phase_b)).mean()))


def plv_matrix(z: np.ndarray, keep: np.ndarray) -> np.ndarray:
    u = z[keep] / np.abs(z[keep])
    return np.abs(u.conj().T @ u) / keep.sum()


def mean_angle_deg(z_a: np.ndarray, z_b: np.ndarray, epochs) -> float:
    """Circular mean over epochs of each epoch's mean phase of a minus b, degrees in [0, 360)."""
    d = z_a * z_b.conj()
    d = d / np.abs(d)
    per = np.array([d[a:b].mean() for a, b in epochs])
    return float(np.degrees(np.angle((per / np.abs(per)).mean())) % 360)


def fingerprint(x: np.ndarray, rate_hz: float, epochs) -> tuple[np.ndarray, np.ndarray]:
    """(spectra, PLV): each source's 2-48 Hz spectrum over its own SD, concatenated; and the
    within-epoch PLV magnitude of every pair, for both beta bands."""
    f, p = epoch_spectrum(x, rate_hz, epochs)
    p = p[(f >= FINGERPRINT_HZ[0]) & (f <= FINGERPRINT_HZ[1])]
    keep, pair = mask(epochs, len(x)), np.triu_indices(x.shape[1], 1)
    sync = [plv_matrix(analytic(x, rate_hz, b), keep)[pair] for b in (BETA1_HZ, BETA2_HZ)]
    return (p / p.std(0)).T.ravel(), np.concatenate(sync)


def pooled_r2(state, stim) -> float:
    """Eq. 8: 1 - mean over features of SSE / SS, the SS taken around the stimulated feature's mean."""
    return float(1 - np.mean([((a - b) ** 2).sum() / ((b - b.mean()) ** 2).sum() for a, b in zip(state, stim)]))
