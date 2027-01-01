"""The paper's measures (2.7) of recorded voltages and spikes. They work on any plant that records
single cells. Settings we haven't found in the paper are required arguments. Units: ms, mV, Hz.
"""
from __future__ import annotations

import numpy as np
from scipy.signal.windows import dpss

from .params import BANDS, NW, TAPERS


def synchronization_index(v):
    """chi (Eq. 12) of voltages, cells x time: sqrt(var of the mean / mean of the vars).
    1 for identical cells, about 1/sqrt(N) for N independent ones."""
    v = np.asarray(v, float)
    single = v.var(axis=1).mean()
    return float(np.sqrt(v.mean(axis=0).var() / single)) if single > 0 else float("nan")


def mean_firing_rate(spike_ms, t_start, t_stop):
    """Spikes per second per cell (Eq. 13, one run). One array of spike times per cell."""
    n = sum(int(((s >= t_start) & (s < t_stop)).sum()) for s in map(np.asarray, spike_ms))
    return n / len(spike_ms) / ((t_stop - t_start) / 1000.0)


def spike_psd(spike_ms, t_start, t_stop, *, bin_ms, pooled, remove_mean):
    """(Hz, power) of spike trains by the multitaper method, NW = 3, 5 tapers, one window (2.7.4).
    Power is one-sided, (spikes/s)^2/Hz.

    We haven't found three settings, so they are required: the bin width; whether the cells' trains are
    summed first (`pooled`) or their spectra averaged; and whether the mean rate is removed, which
    matters for the 1-4 Hz band because the tapers spread 0 Hz over +-1.67 Hz. We haven't found the unit
    of Tables 6 and 7 either, so ratios are easier to compare with them than sizes."""
    n = int(round((t_stop - t_start) / bin_ms))
    x = np.zeros((len(spike_ms), n))
    for row, s in zip(x, spike_ms):
        k = np.floor((np.asarray(s, float) - t_start) / bin_ms + 1e-9).astype(int)
        np.add.at(row, k[(k >= 0) & (k < n)], 1000.0 / bin_ms)
    if pooled:
        x = x.sum(axis=0, keepdims=True)
    if remove_mean:
        x = x - x.mean(axis=1, keepdims=True)
    fs = 1000.0 / bin_ms
    p = (np.abs(np.fft.rfft(x[:, None, :] * dpss(n, NW, TAPERS), axis=-1)) ** 2).mean(axis=(0, 1)) / fs
    p[1:(n + 1) // 2] *= 2.0                       # both signs of every frequency but 0 and Nyquist
    return np.fft.rfftfreq(n, 1.0 / fs), p


def band_power(f, p, band):
    """Integral of the spectrum over "delta" (1-4 Hz) or "beta" (13-30 Hz): the bins inside
    the band, both edges included, times the bin width. Whole bins count, so with the paper's
    0.56 Hz bins delta covers 3.3 Hz and beta 17.2 Hz."""
    lo, hi = BANDS[band]
    return float(p[(f >= lo - 1e-9) & (f <= hi + 1e-9)].sum() * (f[1] - f[0]))


def relative_deviation(power, pd_power, healthy_to_pd):
    """D_f (Eq. 15) over a frequency sweep: |R_f - R| / max |R_f - R|, with R_f the
    power divided by the unstimulated Parkinsonian power and R the healthy/Parkinsonian ratio.

    It is scaled to the sweep's own largest deviation, which is always 1. All NaN if no point deviates."""
    gap = np.abs(np.asarray(power, float) / pd_power - healthy_to_pd)
    return gap / gap.max() if gap.max() > 0 else np.full_like(gap, np.nan)
