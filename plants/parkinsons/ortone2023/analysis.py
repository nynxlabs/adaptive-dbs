"""The paper's measures (section 1.7): spectrum of the 1 ms activity, mean frequency, beta intensity and its bias."""
from __future__ import annotations

import numpy as np
from scipy import signal

from .model import Record

FS = 1000.0
NPERSEG, NOVERLAP, TUKEY = 2000, 1000, 0.25  # section 1.7
BAND = (8.0, 24.0)  # section 1.7
BIAS_DRAWS = 20  # ours: made-up activities averaged for the bias


def spectrum(activity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies (Hz) and mean power density (Hz^2/Hz), 0.5 Hz apart."""
    f, _, power = signal.spectrogram(activity, FS, window=("tukey", TUKEY), nperseg=NPERSEG, noverlap=NOVERLAP, detrend="constant")
    return f, power.mean(axis=1)


def _band(f: np.ndarray, power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = (f >= BAND[0]) & (f <= BAND[1])
    return f[keep], power[keep]


def mean_frequency(f: np.ndarray, power: np.ndarray) -> float:
    """Eq. 4: the power-weighted mean frequency, 8 to 24 Hz. A flat spectrum gives 16."""
    x, y = _band(f, power)
    area = np.trapezoid(y, x)
    return float(np.trapezoid(x * y, x) / area) if area > 0 else float("nan")


def peak_frequency(f: np.ndarray, power: np.ndarray) -> float:
    """Where the spectrum is highest, 8 to 24 Hz. Ours, reported beside Eq. 4, never gated."""
    x, y = _band(f, power)
    return float(x[np.argmax(y)])


def mean_psd(f: np.ndarray, power: np.ndarray) -> float:
    """Eq. 5: mean power density, 8 to 24 Hz."""
    x, y = _band(f, power)
    return float(np.trapezoid(y, x) / (BAND[1] - BAND[0]))


def bias(rate_hz: float, n_cells: int, n_bins: int, rng: np.random.Generator) -> float:
    """Q: Eq. 5 for cells that fire at a constant rate, independent binomial draws per bin."""
    chance = rate_hz / FS
    draws = rng.binomial(n_cells, chance, (BIAS_DRAWS, n_bins)) * FS / n_cells
    return float(np.mean([mean_psd(*spectrum(x)) for x in draws]))


def measures(record: Record, name: str, rng: np.random.Generator) -> dict[str, float]:
    """rate (all cells, Hz), freq (Eq. 4), peak, beta (Eq. 5 minus its bias), of one population. `excess`, ours, is beta over that
    bias: 0 for cells firing independently at a constant rate, 1 when the band holds twice as much."""
    x = record.activity(name)
    f, power = spectrum(x)
    q = bias(float(x.mean()), record.recorded_sizes[name], x.size, rng)
    beta = mean_psd(f, power) - q
    return {"rate": record.rate(name), "freq": mean_frequency(f, power), "peak": peak_frequency(f, power), "beta": beta,
            "excess": beta / q if q > 0 else float("nan")}
