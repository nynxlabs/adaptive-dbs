"""Measures of Olumuyiwa & Kumar (2025), III.D and III.E, and an order parameter and a spectrum of our own.

Spikes are rows (step of 0.1 ms, neuron), as `Network.advance` returns them.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

from .params import BIN_MS, DT_MS, N_E, N_I, RATE_WINDOW_MS

SIZES = {"E": N_E, "I": N_I}


def _steps(spikes: np.ndarray, population: str) -> np.ndarray:
    e = spikes[:, 1] < N_E
    return spikes[e if population == "E" else ~e, 0]


def mean_rate(spikes: np.ndarray, population: str, n_steps: int) -> float:
    """Mean firing rate in Hz: a 50 ms window moved by one step, averaged over every place it fits (III.D)."""
    width = round(RATE_WINDOW_MS / DT_MS)
    if n_steps < width:
        raise ValueError("the record is shorter than the window")
    total = np.concatenate([[0], np.cumsum(np.bincount(_steps(spikes, population), minlength=n_steps))])
    return float(np.mean(total[width:] - total[:-width]) * 1000.0 / RATE_WINDOW_MS / SIZES[population])


def spectrum(spikes: np.ndarray, population: str, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """(Hz, power) of the spike counts in 2.5 ms bins (III.E). The paper used MATLAB's pspectrum; this is Welch with
    1 s Hann windows, so its power has other units and only frequencies and comparisons carry over."""
    bin_steps = round(BIN_MS / DT_MS)
    n = n_steps // bin_steps
    counts = np.bincount(_steps(spikes, population) // bin_steps, minlength=n)[:n].astype(float)
    fs = 1000.0 / BIN_MS
    return welch(counts, fs=fs, nperseg=min(n, round(fs)))


def band_power(f: np.ndarray, power: np.ndarray, lo: float, hi: float) -> float:
    keep = (f >= lo) & (f <= hi)
    return float(np.trapezoid(power[keep], f[keep]))


def peak_hz(f: np.ndarray, power: np.ndarray, lo: float = 4.0, hi: float = 200.0) -> float:
    keep = (f >= lo) & (f <= hi)
    return float(f[keep][np.argmax(power[keep])])


def order_parameter(spikes: np.ndarray, population: str, n_steps: int, every: int = 10) -> float:
    """Mean Kuramoto order parameter. Ours: a neuron's phase grows by 2 pi, evenly, from one spike to the next. Only
    neurons between two of their own spikes count, and only moments with at least two of them; nan if there is none."""
    first = 0 if population == "E" else N_E
    grid = np.arange(0, n_steps, every)
    total, count = np.zeros(len(grid), complex), np.zeros(len(grid))
    s = spikes[np.argsort(spikes[:, 1], kind="stable")]
    for i in range(first, first + SIZES[population]):
        t = s[slice(*np.searchsorted(s[:, 1], [i, i + 1])), 0]
        if len(t) < 2:
            continue
        k = np.searchsorted(t, grid, side="right") - 1
        ok = (k >= 0) & (k < len(t) - 1)
        k = k[ok]
        total[ok] += np.exp(2j * np.pi * (grid[ok] - t[k]) / (t[k + 1] - t[k]))
        count[ok] += 1
    ok = count >= 2
    return float(np.mean(np.abs(total[ok]) / count[ok])) if ok.any() else float("nan")
