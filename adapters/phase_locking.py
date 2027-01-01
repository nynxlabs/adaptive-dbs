"""Phase locking, spectra and bursts of a cell population, from Koelman & Lowery (2019), Signal Analysis.

Written from the paper (Front Comput Neurosci 13:77, PMC6848887, CC BY 4.0). They work on any circuit
that records single cells. A setting we didn't find in the paper, and that changes the number, is a
required argument. Times in ms, voltages as cells x samples.

numpy + scipy (the optional `signal` extra) for the spectrum and the phase; the rest is numpy only.
"""
from __future__ import annotations

import numpy as np

SEGMENT_S = 2.0                  # Welch, 50% overlap, Hann window: 0.5 Hz bins
BETA_BAND = (13.0, 30.0)         # Fig. 2 caption: where the phase's centre frequency is looked for
PHASE_BANDWIDTH_HZ = 8.0
PHASE_ORDER = 4                  # Butterworth, run forwards and backwards
POWER_BANDWIDTH_HZ = 5.0         # Fig. 6
BURST_MIN_SPIKES, BURST_MAX_ISI = 4, 20.0


def _signal():
    try:
        import scipy.signal as ss
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("these measures need scipy: install adaptive-dbs[signal]") from e
    return ss


# ---------------------------------------------------------------- spectrum
def population_psd(v, dt_ms):
    """(Hz, PSD): mean over cells of each somatic voltage's Welch spectrum. Each segment's
    mean is removed: SciPy's default, and our choice."""
    v = np.atleast_2d(np.asarray(v, float))
    n = round(SEGMENT_S * 1000.0 / dt_ms)
    if v.shape[1] < n:
        raise ValueError(f"the recording is shorter than one {SEGMENT_S:g} s segment")
    f, p = _signal().welch(v, fs=1000.0 / dt_ms, window="hann", nperseg=n, noverlap=n // 2,
                           detrend="constant", axis=-1)
    return f, p.mean(axis=0)


def _in_band(f, lo, hi):
    keep = (f >= lo - 1e-9) & (f <= hi + 1e-9)
    if not keep.any():
        raise ValueError(f"no frequency bin in {lo:g}-{hi:g} Hz")
    return keep


def peak_frequency(f, p, band=BETA_BAND):
    """Frequency of the largest bin in 13-30 Hz (Fig. 2 caption)."""
    keep = _in_band(f, *band)
    return float(f[keep][np.argmax(p[keep])])


def band_power(f, p, center_hz, *, how):
    """Power in a 5 Hz band around `center_hz`: `how="mean"` averages the bins
    (Fig. 6B), `how="integral"` integrates them (Fig. 6D)."""
    keep = _in_band(f, center_hz - POWER_BANDWIDTH_HZ / 2, center_hz + POWER_BANDWIDTH_HZ / 2)
    if how == "mean":
        return float(p[keep].mean())
    if how == "integral":
        return float(p[keep].sum() * (f[1] - f[0]))
    raise ValueError("how must be 'mean' or 'integral'")


# ---------------------------------------------------------------- phase
def instantaneous_phase(v, dt_ms, center_hz):
    """Phase (rad, 0 at a peak) of the population's mean voltage in an 8 Hz band around `center_hz`:
    Butterworth band-pass without phase shift, then the Hilbert transform.

    We read "4th order" as SciPy's argument N = 4. `v` can also be one signal, such as an LFP. The first and
    last few cycles carry the filter's edge effects.
    """
    ss = _signal()
    lo, hi = center_hz - PHASE_BANDWIDTH_HZ / 2, center_hz + PHASE_BANDWIDTH_HZ / 2
    if lo <= 0:
        raise ValueError("the 8 Hz band reaches 0 Hz: center_hz must be above 4")
    sos = ss.butter(PHASE_ORDER, (lo, hi), btype="bandpass", fs=1000.0 / dt_ms, output="sos")
    return np.angle(ss.hilbert(ss.sosfiltfilt(sos, np.atleast_2d(np.asarray(v, float)).mean(axis=0))))


def cell_vectors(spike_ms, phase, dt_ms, t_start=0.0):
    """One complex number per cell: the mean of exp(i phase) over its spikes. The length
    is the cell's phase locking (0 to 1), the angle its preferred phase; nan for a cell without spikes.
    `phase[0]` belongs to `t_start`; spikes outside the recorded phase are left out."""
    out = np.full(len(spike_ms), complex("nan"))
    for i, s in enumerate(spike_ms):
        z = _spike_phasors(s, phase, dt_ms, t_start)
        if len(z):
            out[i] = z.mean()
    return out


def _spike_phasors(s, phase, dt_ms, t_start):
    if np.ndim(s) != 1:
        raise ValueError("spike_ms must hold one array of spike times per cell")
    k = np.rint((np.asarray(s, float) - t_start) / dt_ms).astype(int)
    return np.exp(1j * np.asarray(phase)[k[(k >= 0) & (k < len(phase))]])


def population_vector(spike_ms, phase, dt_ms, t_start=0.0, *, over):
    """The population's vector, averaged your way: `over="cells"` weighs every firing cell equally,
    `over="spikes"` every spike. We didn't find which one the paper uses."""
    if over == "cells":
        z = cell_vectors(spike_ms, phase, dt_ms, t_start)
        z = z[~np.isnan(z)]
    elif over == "spikes":
        z = np.concatenate([_spike_phasors(s, phase, dt_ms, t_start) for s in spike_ms])
    else:
        raise ValueError("over must be 'cells' or 'spikes'")
    return complex(z.mean()) if len(z) else complex("nan")


# ---------------------------------------------------------------- bursts
def find_bursts(spike_ms):
    """[(first, last)] spike indices of each burst: at least four spikes in a row with intervals of
    20 ms or less (plus 1e-6 ms, for the rounding of a simulator's clock)."""
    s = np.asarray(spike_ms, float)
    if len(s) < BURST_MIN_SPIKES:
        return []
    cuts = np.flatnonzero(np.diff(s) > BURST_MAX_ISI + 1e-6) + 1
    edges = np.concatenate([[0], cuts, [len(s)]])
    return [(int(a), int(b) - 1) for a, b in zip(edges[:-1], edges[1:]) if b - a >= BURST_MIN_SPIKES]


def burst_metrics(spike_ms, duration_ms):
    """Fig. 3F's three measures for one cell: bursts per second, firing rate
    inside bursts (Hz) and the coefficient of variation of all intervals. The figure plots medians over
    cells. The rate inside a burst is intervals over time, averaged over bursts: our reading."""
    s = np.asarray(spike_ms, float)
    bursts, isi = find_bursts(s), np.diff(s)
    inside = [1000.0 * (b - a) / (s[b] - s[a]) for a, b in bursts]
    return {"burst_rate_hz": 1000.0 * len(bursts) / duration_ms,
            "intra_burst_rate_hz": float(np.mean(inside)) if inside else float("nan"),
            "cv_isi": float(isi.std() / isi.mean()) if len(isi) > 1 else float("nan")}
