"""The reduced model's steady states and stability, solved from Eqs. 1-6, and a rhythm measure."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.signal import welch

from .params import Params


def linear_state(p: Params, h: float) -> np.ndarray:
    """Activities (ctx, str, stn, gpi, th) if all populations are above threshold and both circuits equal. May come out negative."""
    g, t = p.g, p.threshold
    a = np.array([[1, 0, 0, 0, -g["ctx_th"]], [-g["str_ctx"], 1, 0, 0, 0], [-g["stn_ctx"], 0, 1, 0, 0],
                  [0, g["gpi_str"], -(1 + p.gamma) * g["gpi_stn"], 1, 0], [0, 0, 0, g["th_gpi"], 1.0]])
    return np.linalg.solve(a, [h - t["ctx"], -t["str"], -t["stn"], -t["gpi"], -t["th"]])


def linear_window(p: Params) -> tuple[float, float]:
    """The cortical inputs between which `linear_state` has every activity above zero."""
    at0 = linear_state(p, 0.0)
    slope = linear_state(p, 1.0) - at0
    edge = -at0 / np.where(slope == 0, np.nan, slope)
    return float(np.nanmax(edge[slope > 0])), float(np.nanmin(np.append(edge[slope < 0], np.inf)))


def loop_gain(p: Params, lam: complex, symmetric: bool = True) -> complex:
    """The factor of Eq. 14 whose zeros are the growth rates (1/ms) of modes with the circuits in step, or opposed."""
    tau, d = p.tau, p.delays
    late_plus = sum(d[q] for q in ("ctx_th", "th_gpi", "gpi_str", "str_ctx"))
    late_minus = sum(d[q] for q in ("ctx_th", "th_gpi", "gpi_stn", "stn_ctx"))
    x, slow = 1 + lam * tau, 1 + lam * tau * p.mu
    cross = 1 + p.gamma if symmetric else 1 - p.gamma
    return slow * (x**4 - p.g_plus * np.exp(-lam * late_plus)) + cross * p.g_minus * x * np.exp(-lam * late_minus)


def onset_frequency(delay_ms: float, tau_ms: float) -> float:
    """Hz of the first oscillation with one loop delay and mu = 1: 4 atan(tau nu) + delay nu = pi, i.e. from Eq. 14."""
    nu = brentq(lambda v: 4 * math.atan(tau_ms * v) + delay_ms * v - math.pi, 0.0, 1.0 / tau_ms)
    return 1000.0 * nu / (2 * math.pi)


def rhythm(x: np.ndarray, dt_ms: float, band: tuple[float, float] = (4.0, 20.0), segment_s: float = 4.0) -> tuple[float, float]:
    """Frequency (Hz) of the highest peak in the band, and amplitude (in x's units) of a sine with the band's power."""
    fs = 1000.0 / dt_ms
    nper = min(len(x), round(segment_s * fs))
    f, s = welch(x, fs, nperseg=nper, detrend="constant")
    inside = (f >= band[0]) & (f <= band[1])
    return float(f[inside][np.argmax(s[inside])]), float(math.sqrt(2 * np.sum(s[inside]) * (f[1] - f[0])))
