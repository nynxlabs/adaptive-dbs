"""Outcome measures: firing rates, multitaper spike spectra, 7-35 Hz band power, PSTHs.

out.spectrum: the paper used Chronux (1 s window, 0.1 s step, tapers [3 5]) on spike times.
We bin spikes at 1 ms, subtract each window's mean, and apply 5 DPSS tapers with NW = 3;
the population spectrum averages the per-neuron spectra (out.spectrum_pooling ->
gap.spectrum_pooling) or, with pooling="pooled", uses the summed train.
"""
from __future__ import annotations

import numpy as np
from scipy.signal.windows import dpss

from .params import N_CELLS


def spike_counts(sp: dict, n_networks: int, t0: float, t1: float, bin_ms: float = 1.0) -> np.ndarray:
    """Binned spike counts (n_networks, 10, n_bins) of one population's step()/simulate() spikes."""
    n_bins = int(round((t1 - t0) / bin_ms))
    out = np.zeros((n_networks, N_CELLS, n_bins))
    m = (sp["t"] >= t0) & (sp["t"] < t1)
    k = np.minimum(((sp["t"][m] - t0) / bin_ms).astype(int), n_bins - 1)
    np.add.at(out, (sp["net"][m], sp["cell"][m], k), 1.0)
    return out


def rates(sp: dict, n_networks: int, t0: float, t1: float) -> np.ndarray:
    """Mean rate per cell (n_networks, 10) in spikes/s over [t0, t1) ms (out.firing_rate)."""
    out = np.zeros((n_networks, N_CELLS))
    m = (sp["t"] >= t0) & (sp["t"] < t1)
    np.add.at(out, (sp["net"][m], sp["cell"][m]), 1.0)
    return out / ((t1 - t0) / 1000.0)


def multitaper_psd(x: np.ndarray, fs: float, nw: float = 3.0, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """One-sided multitaper PSD of x (..., n) after removing its mean; returns (freqs, psd)."""
    n = x.shape[-1]
    tapers = dpss(n, nw, k)  # (k, n), unit energy
    x = x - x.mean(axis=-1, keepdims=True)
    spec = np.fft.rfft(x[..., None, :] * tapers, axis=-1)
    psd = (np.abs(spec) ** 2).mean(axis=-2) / fs
    psd[..., 1:] *= 2.0
    return np.fft.rfftfreq(n, 1.0 / fs), psd


def spectrogram(x: np.ndarray, fs: float, win_s: float = 1.0, step_s: float = 0.1,
                nw: float = 3.0, k: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sliding-window multitaper spectrogram of x (..., n): (window centres s, freqs, S (..., n_win, n_freq))."""
    win, step = int(round(win_s * fs)), int(round(step_s * fs))
    win = min(win, x.shape[-1])  # shorter signals: one window over all of it
    starts = np.arange(0, x.shape[-1] - win + 1, step)
    segs = np.stack([x[..., s:s + win] for s in starts], axis=-2)
    freqs, s = multitaper_psd(segs, fs, nw, k)
    return (starts + win / 2) / fs, freqs, s


def population_spectrum(sp: dict, n_networks: int, t0: float, t1: float, pooling: str = "mean",
                        win_s: float = 1.0, step_s: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Time-averaged spike spectrum per network (freqs, (n_networks, n_freq)) (out.spectrum)."""
    counts = spike_counts(sp, n_networks, t0, t1, 1.0) * 1000.0  # spikes/s per 1 ms bin
    if pooling == "pooled":
        counts = counts.sum(axis=1, keepdims=True)
    _, freqs, s = spectrogram(counts, 1000.0, win_s, step_s)
    return freqs, s.mean(axis=(1, 2))


def band_power(freqs: np.ndarray, psd: np.ndarray, lo: float = 7.0, hi: float = 35.0) -> np.ndarray:
    """Integral of psd over [lo, hi] Hz (out.band_power)."""
    m = (freqs >= lo) & (freqs <= hi)
    return np.trapezoid(psd[..., m], freqs[m], axis=-1)


def psth(sp: dict, pulse_times: np.ndarray, n_networks: int, pre_ms: float = 100.0, post_ms: float = 400.0,
         bin_ms: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Peri-stimulus histogram (psth.protocol; window gap.psth_window): spikes/s per cell,
    averaged over every cell of every network and every pulse. Returns (bin starts, rate)."""
    edges = np.arange(-pre_ms, post_ms + bin_ms / 2, bin_ms)
    counts = np.zeros(edges.size - 1)
    for t_p in pulse_times:
        counts += np.histogram(sp["t"] - t_p, edges)[0]
    return edges[:-1], counts / (len(pulse_times) * n_networks * N_CELLS * bin_ms / 1000.0)
