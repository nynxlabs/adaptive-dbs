"""The paper's four tremor measures (Methods, Time-series Analysis).

The STN voltage is cut into windows, Hann-tapered and Fourier transformed. With P the power spectrum:

    SNR1 = max P over 4-8 Hz                          / mean P over 3-30 Hz
    SNR2 = max P over 4 Hz around the 3-8 Hz peak     / the same mean
    SNR3, SNR4: as SNR1 and SNR2, with the band's mean instead of its maximum

each averaged over the windows. The paper's windows are "around 0.8s" of 8.2 s; ours are ten of 0.82 s.
"""
from __future__ import annotations

import numpy as np

TREMOR_HZ, WIDE_HZ, SEARCH_HZ, DELTA_HZ = (4.0, 8.0), (3.0, 30.0), (3.0, 8.0), 4.0
CRITICAL_SNR1 = 3.7  # Results: the critical value in the patient study the measure comes from
_EPS = 1e-9
SILENT_MV = 1e-3  # a window that moves less than this has no spectrum worth a ratio: SNR 0 (ours)


def _band(f: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (f >= lo - _EPS) & (f <= hi + _EPS)


def spectra(v: np.ndarray, sample_ms: float, window_s: float) -> tuple[np.ndarray, np.ndarray]:
    """(frequencies in Hz, power (windows, frequencies)); leftover samples at the end are dropped."""
    n = round(1000.0 * window_s / sample_ms)
    k = len(v) // n
    if k < 1:
        raise ValueError(f"{len(v)} samples don't fill one window of {n}")
    # periodic Hann: a constant voltage leaks into the first bin above 0 Hz only
    taper = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    p = np.abs(np.fft.rfft(np.reshape(v[:k * n], (k, n)) * taper, axis=1)) ** 2 / n
    return np.fft.rfftfreq(n, sample_ms / 1000.0), p


def snr(v: np.ndarray, sample_ms: float, window_s: float = 0.82, average: str = "ratios") -> np.ndarray:
    """(SNR1, SNR2, SNR3, SNR4). `average`: "ratios" = mean of each window's SNR, as the paper words it;
    "spectra" = SNR of the mean spectrum."""
    f, p = spectra(v, sample_ms, window_s)
    n = round(1000.0 * window_s / sample_ms)
    silent = np.ptp(np.reshape(v[:len(p) * n], (len(p), n)), axis=1) < SILENT_MV
    if average == "spectra":
        p, silent = p.mean(axis=0, keepdims=True), silent.all(keepdims=True)
    elif average != "ratios":
        raise ValueError(f"average must be 'ratios' or 'spectra', not {average!r}")
    wide = p[:, _band(f, *WIDE_HZ)].mean(axis=1)
    fixed, search = _band(f, *TREMOR_HZ), np.nonzero(_band(f, *SEARCH_HZ))[0]
    out = np.zeros((len(p), 4))
    for i, q in enumerate(p):
        peak = f[search[np.argmax(q[search])]]
        near = _band(f, peak - DELTA_HZ / 2, peak + DELTA_HZ / 2)
        if not silent[i]:
            out[i] = np.array([q[fixed].max(), q[near].max(), q[fixed].mean(), q[near].mean()]) / wide[i]
    return out.mean(axis=0)


def tremor_frequency(v: np.ndarray, sample_ms: float) -> float:
    """Where the spectrum of the whole stretch peaks within 3-8 Hz. Our measure: we didn't
    find how the paper reads its frequencies. Over 8.2 s it resolves 0.12 Hz."""
    f, p = spectra(v, sample_ms, len(v) * sample_ms / 1000.0)
    i = np.nonzero(_band(f, *SEARCH_HZ))[0]
    return float(f[i[np.argmax(p[0, i])]])


def spike_count(v: np.ndarray, level_mv: float = -20.0) -> int:
    """Upward crossings of `level_mv` (ours)."""
    return int(np.sum((v[:-1] < level_mv) & (v[1:] >= level_mv)))
