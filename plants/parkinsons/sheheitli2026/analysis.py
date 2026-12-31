"""The paper's measures (Methods, Spectral analysis to Spike-triggered average). Spikes are (step, cell) rows.

`Measures` holds what we couldn't find in the paper. Frequencies in Hz; the LFP stand-in is in model units.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d, minimum_filter1d

from . import params as p

FS_HZ = 1400.0  # LFP proxy
BETA_HZ = (13.0, 30.0)
CV_BOUNDARY = 0.5  # Synchronization measure
WELCH = 3780  # Table 1, samples
PHASE_BINS, SURROGATES = 18, 200


@dataclass(frozen=True)
class Measures:
    """Our choices where we couldn't find a detail of the measures in the paper."""

    floor_kernel: Literal["sigma", "fwhm"] = "sigma"  # what "30 Hz Gaussian kernel" is
    filter_order: int = 4  # Butterworth band-pass, run forwards and backwards
    low_edge_hz: float = 1.0  # lowest edge of the phase band, when the slow peak is under 5 Hz

    def __post_init__(self) -> None:
        if self.floor_kernel not in ("sigma", "fwhm") or self.filter_order < 1 or self.low_edge_hz <= 0:
            raise ValueError(f"unknown reading in {self}")


# ---------------------------------------------------------------- LFP


def downsample(lfp: np.ndarray) -> np.ndarray:
    """20 kHz to 1400 Hz with scipy's polyphase filter."""
    return signal.resample_poly(lfp, 7, 100)


def spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return signal.welch(x, FS_HZ, window="hann", nperseg=WELCH, noverlap=WELCH // 2, detrend="linear")


def relative_beta(f: np.ndarray, power: np.ndarray) -> float:
    band = (f >= BETA_HZ[0]) & (f <= BETA_HZ[1])
    return float(np.trapezoid(power[band], f[band]) / np.trapezoid(power, f))


def _peaks(y: np.ndarray, df: float, separation_hz: float, prominence: float) -> tuple[np.ndarray, np.ndarray]:
    i, info = signal.find_peaks(y, distance=max(1, round(separation_hz / df)), prominence=prominence)
    return i, info["prominences"]


def hfo_peak(f: np.ndarray, power: np.ndarray, m: Measures = Measures(), *, several: Literal["centroid", "top"] = "centroid") -> float:
    """HFO centre frequency from the spectral floor, NaN if there is none. `several` is the rule for more than one
    maximum: the centroid (STN-only model) or the most prominent one (loop). Maxima are found on the whole floor, then cut
    to 100 to 600 Hz."""
    df = f[1] - f[0]
    floor = minimum_filter1d(power, max(1, round(40.0 / df)))
    sigma = 30.0 if m.floor_kernel == "sigma" else 30.0 / math.sqrt(8.0 * math.log(2.0))
    floor = gaussian_filter1d(floor, sigma / df)
    i, prominence = _peaks(floor, df, 50.0, 0.02 * floor[f > 150.0].max())
    keep = (f[i] >= 100.0) & (f[i] <= 600.0)
    i, prominence = i[keep], prominence[keep]
    if len(i) == 0:
        return float("nan")
    if len(i) > 1 and several == "centroid":
        band = (f >= 200.0) & (f <= 500.0)
        return float((f[band] * power[band]).sum() / power[band].sum())
    return float(f[i[np.argmax(prominence)]])


def slow_peak(f: np.ndarray, power: np.ndarray) -> float:
    """Lowest prominent peak of the smoothed 3 to 50 Hz spectrum, NaN if there is none."""
    band = (f >= 3.0) & (f <= 50.0)
    f, df = f[band], f[1] - f[0]
    y = gaussian_filter1d(power[band], 2.0 / df)
    i, _ = _peaks(y, df, 3.0, 0.05 * np.ptp(y))
    return float(f[i[0]]) if len(i) else float("nan")


# ---------------------------------------------------------------- phase-amplitude coupling


def _analytic(x: np.ndarray, lo: float, hi: float, order: int) -> np.ndarray:
    sos = signal.butter(order, (lo, min(hi, 0.499 * FS_HZ)), btype="bandpass", fs=FS_HZ, output="sos")
    return signal.hilbert(signal.sosfiltfilt(sos, x))


def envelope(x: np.ndarray, hfo_hz: float, m: Measures = Measures()) -> np.ndarray:
    """HFO amplitude, 50 Hz either side of the peak and never below 80 Hz."""
    return np.abs(_analytic(x, max(80.0, hfo_hz - 50.0), hfo_hz + 50.0, m.filter_order))


def phase_bins(x: np.ndarray, slow_hz: float, m: Measures = Measures()) -> np.ndarray:
    phase = np.angle(_analytic(x, max(m.low_edge_hz, slow_hz - 4.0), slow_hz + 4.0, m.filter_order))
    return np.minimum(((phase + np.pi) / (2 * np.pi) * PHASE_BINS).astype(int), PHASE_BINS - 1)


def modulation_index(bins: np.ndarray, amplitude: np.ndarray) -> float:
    """Tort's index: divergence of the mean amplitude per phase bin from uniform, over log(18)."""
    count = np.bincount(bins, minlength=PHASE_BINS)
    if (count == 0).any():
        return float("nan")
    mean = np.bincount(bins, amplitude, PHASE_BINS) / count
    q = mean / mean.sum()
    q = q[q > 0]
    return float(1.0 + (q * np.log(q)).sum() / math.log(PHASE_BINS))


@dataclass(frozen=True)
class Coupling:
    index: float
    z: float
    p: float
    phase_hz: float


def coupling(x: np.ndarray, slow_hz: float, hfo_hz: float, rng: np.random.Generator, m: Measures = Measures()) -> Coupling:
    """Modulation index with its circular-shift test. Without an HFO peak there is no index (NaN). Without a slow
    peak, the largest index over phase bands centred on 8 to 35 Hz, 1 Hz apart; the test then uses that band."""
    if math.isnan(hfo_hz):
        return Coupling(float("nan"), float("nan"), float("nan"), float("nan"))
    amplitude = envelope(x, hfo_hz, m)
    centres = [slow_hz] if not math.isnan(slow_hz) else np.arange(8.0, 36.0)
    options = [phase_bins(x, c, m) for c in centres]
    values = [modulation_index(b, amplitude) for b in options]
    best = int(np.nanargmax(values)) if not np.isnan(values).all() else 0
    n = len(x)
    null = np.array([modulation_index(options[best], np.roll(amplitude, s))
                     for s in rng.integers(round(0.1 * n), round(0.9 * n), SURROGATES, endpoint=True)])
    return Coupling(values[best], float((values[best] - null.mean()) / null.std()),
                    float((1 + (null >= values[best]).sum()) / (1 + SURROGATES)), float(centres[best]))


# ---------------------------------------------------------------- spikes


def counts(spikes: np.ndarray, n_steps: int, bin_ms: float) -> np.ndarray:
    """Population spike count in bins of `bin_ms`, whole bins only."""
    width = round(bin_ms / p.DT_MS)
    n = n_steps // width
    return np.bincount(spikes[spikes[:, 0] < n * width, 0] // width, minlength=n)


def synchrony(spikes: np.ndarray, n_steps: int) -> float:
    """CV of the population spike count in 2 ms bins."""
    x = counts(spikes, n_steps, 2.0)
    return float(x.std() / x.mean()) if x.any() else float("nan")


def mean_rate(spikes: np.ndarray, n_steps: int, n_cells: int) -> float:
    return len(spikes) / (n_cells * n_steps * p.DT_MS / 1000.0)


def intervals(spikes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(intervals in ms, their cell), pooled over cells. Rows must be in time order."""
    cells = spikes[:, 1]
    if len(cells) and 0 <= cells.min() and cells.max() <= np.iinfo(np.uint16).max:
        cells = cells.astype(np.uint16)  # numpy sorts 16-bit integers by radix, several times faster
    order = np.argsort(cells, kind="stable")
    step, cell = spikes[order, 0].astype(np.int64), spikes[order, 1]
    same = cell[1:] == cell[:-1]
    return np.diff(step)[same] * p.DT_MS, cell[1:][same]


def bursting(isi: np.ndarray, cell: np.ndarray, n_cells: int) -> np.ndarray:
    """Per cell: at least one interval below 10 ms and at least one above 30 ms."""
    short, long = np.zeros(n_cells, bool), np.zeros(n_cells, bool)
    short[cell[isi < 10.0]] = True
    long[cell[isi > 30.0]] = True
    return short & long


def intraburst_hz(isi: np.ndarray) -> float:
    """Most common interval between 1 and 10 ms (0.25 ms bins), as a frequency."""
    x = isi[(isi >= 1.0) & (isi <= 10.0)]
    if len(x) == 0:
        return float("nan")
    n, edges = np.histogram(x, np.arange(1.0, 10.01, 0.25))
    k = int(np.argmax(n))
    return 2000.0 / (edges[k] + edges[k + 1])


def interburst_hz(isi: np.ndarray) -> float:
    """Most common frequency (1 Hz bins) among intervals above 30 ms. The recipe is ours; we found only the peaks in the paper."""
    x = 1000.0 / isi[isi > 30.0]
    if len(x) == 0:
        return float("nan")
    n, edges = np.histogram(x, np.arange(0.5, 34.0, 1.0))
    k = int(np.argmax(n))
    return float(edges[k] + 0.5)


def triggered_envelope(spikes: np.ndarray, amplitude: np.ndarray, n_cells: int) -> np.ndarray:
    """HFO envelope around spikes, -50 to 50 ms, over the envelope's mean. `amplitude` is at FS_HZ. Spikes too close
    to either end are left out."""
    enough = np.bincount(spikes[:, 1], minlength=n_cells) >= 10
    at = np.round(spikes[enough[spikes[:, 1]], 0] * p.DT_MS / 1000.0 * FS_HZ).astype(int)
    half = round(0.05 * FS_HZ)
    at = at[(at >= half) & (at < len(amplitude) - half)]
    if len(at) == 0:
        return np.full(2 * half + 1, np.nan)
    weight = np.bincount(at, minlength=len(amplitude))
    hit = np.flatnonzero(weight)
    lags = np.arange(-half, half + 1)
    return np.array([(weight[hit] * amplitude[hit + k]).sum() for k in lags]) / weight.sum() / amplitude.mean()
