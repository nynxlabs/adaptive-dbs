"""Synchrony and tremor-band measures of a cell population, from Shi, Du & Wang (2021), 2.4.

Written from the paper (Neural Plasticity 2021:6640105, PMC7984917, CC BY 4.0). They work on any plant that
records single cells. What we didn't find in the paper, and changes the number, is a required argument.
"""
from __future__ import annotations

import numpy as np

BIN_MS = 5.0                 # 2.4.1: spike counts
TREMOR_BAND = (2.0, 10.0)    # Eqs. 11, 12, Hz
TOTAL_BAND = (0.0, 30.0)     # Eq. 11, Hz


def _variance_ratio(x):
    """Variance over time of the population mean, over the mean variance of the cells."""
    x = np.asarray(x, float)
    if x.ndim != 2:
        raise ValueError("expected an array of cells x time")
    single = x.var(axis=1).mean()
    if single == 0:
        return float("nan")                     # nothing varies: synchrony isn't defined
    return float(x.mean(axis=0).var() / single)


def voltage_synchrony(v):
    """SV of membrane voltages, cells x time (Eq. 8). 1 when all cells are identical."""
    return _variance_ratio(v)


def spike_synchrony(spike_ms, t_start, t_stop, bin_ms=BIN_MS):
    """SS of spike trains (Eqs. 9, 10): the same ratio on spike counts in 5 ms bins.
    `spike_ms` holds one array of spike times per cell. A last bin cut short by t_stop is left out."""
    n = int(np.floor((t_stop - t_start) / bin_ms + 1e-9))
    if n < 1:
        raise ValueError("the window is shorter than one bin")
    edges = t_start + bin_ms * np.arange(n + 1)
    # floor, so every bin includes its start and leaves out its end (np.histogram's last bin doesn't)
    counts = np.zeros((len(spike_ms), n))
    for row, s in zip(counts, spike_ms):
        s = np.asarray(s, float)
        s = s[(s >= edges[0]) & (s < edges[-1])]
        np.add.at(row, np.searchsorted(edges, s, side="right") - 1, 1)
    return _variance_ratio(counts)


def population_spectrum(x, dt_ms, *, remove_mean):
    """(Hz, power) of a population signal by one plain FFT (2.4.2).

    We didn't find whether the signal's mean is taken out first. Eq. 11 integrates from 0 Hz,
    so with a mean of tens of mV left in, the index is close to 0 whatever the oscillation:
    `remove_mean` has no default. Power is in arbitrary units (both measures are ratios).
    """
    x = np.asarray(x, float)
    if x.ndim != 1:
        raise ValueError("expected one population signal")
    if remove_mean:
        x = x - x.mean()
    p = np.abs(np.fft.rfft(x)) ** 2
    p[1:(len(x) + 1) // 2] *= 2.0               # both signs of every frequency but 0 and Nyquist
    return np.fft.rfftfreq(len(x), dt_ms / 1000.0), p


def _band(f, band):
    keep = (f >= band[0] - 1e-9) & (f <= band[1] + 1e-9)
    if not keep.any():
        raise ValueError(f"no frequency bin in {band} Hz: the signal is too short")
    return keep


def tremor_oscillation_index(f, p):
    """OItremor: power in 2-10 Hz over power in 0-30 Hz (Eq. 11). Sums of equal bins."""
    return float(p[_band(f, TREMOR_BAND)].sum() / p[_band(f, TOTAL_BAND)].sum())


def peak_tremor_power(f, p, *, total_band):
    """Largest bin in 2-10 Hz of the spectrum divided by its total power (Eq. 12).

    We didn't find the range of the total power, so `total_band` (Hz) is required. The value also depends
    on the bin width, so on the length of the recording.
    """
    return float(p[_band(f, TREMOR_BAND)].max() / p[_band(f, total_band)].sum())
