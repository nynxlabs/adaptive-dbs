"""Linear stability of the models of Pavlides, Hogan & Bogacz 2015 with F(x) = x.

Full linear model (Results, connection weights): Eq. 1 with F(x) = x has the characteristic function

    H(z) = [(1 + z tau_S) D_G + w_GS w_SG e^(-z (T_GS + T_SG))] D_C
           + w_CS w_SC e^(-z (T_CS + T_SC)) (1 + z tau_I) D_G
    D_G  = 1 + z tau_G + w_GG e^(-z T_GG)
    D_C  = (1 + z tau_E)(1 + z tau_I) + w_CC^2 e^(-2 z T_CC)

and is stable when every root of H has a negative real part. Constant inputs don't matter.

Reduced model (Eqs. 7-8), time in units of tau:

    (z^2 + 2 z + w_GS w_SG + 1) + w_SS (z + 1) e^(-z T) = 0

Its boundary is derived here from this equation. The paper takes it from Cooke & Grossman (1982),
Eq. 15, which we haven't read. Times ms, frequencies Hz.
"""
from __future__ import annotations

import numpy as np

from .params import Params


def _parts(z, p: Params):
    e = np.exp
    D_G = 1 + z * p.tau_G + p.w_GG * e(-z * p.T_GG)
    D_C = (1 + z * p.tau_E) * (1 + z * p.tau_I) + p.w_CC ** 2 * e(-2 * z * p.T_CC)
    stn_gpe = (1 + z * p.tau_S) * D_G + p.w_GS * p.w_SG * e(-z * (p.T_GS + p.T_SG))
    long_loop = p.w_CS * p.w_SC * e(-z * (p.T_CS + p.T_SC)) * (1 + z * p.tau_I) * D_G
    return stn_gpe, D_C, long_loop


def characteristic(z, p: Params):
    """H(z), z in 1/ms."""
    a, D_C, b = _parts(np.asarray(z, dtype=complex), p)
    return a * D_C + b


def _seen_by_stn(z, p: Params):
    """H without the factors the STN can't see: with w_CS = 0 the cortex doesn't reach it (Fig. 5
    asks whether the STN activity is stable)."""
    a, D_C, b = _parts(np.asarray(z, dtype=complex), p)
    return a if p.w_CS == 0 else a * D_C + b


def unstable_roots(p: Params, stn: bool = True, n: int = 40001, w_max: float = 5.0) -> int:
    """How many roots have a positive real part, by the argument principle along z = i w (w in rad/ms,
    up to w_max). H is divided by its delay-free, undriven product, which has no such roots."""
    w = np.linspace(0.0, 1.0, n) ** 2 * w_max
    z = 1j * w
    if stn and p.w_CS == 0:
        h = _seen_by_stn(z, p) / ((1 + z * p.tau_S) * (1 + z * p.tau_G))
    else:
        h = characteristic(z, p) / ((1 + z * p.tau_S) * (1 + z * p.tau_G) * (1 + z * p.tau_E) * (1 + z * p.tau_I))
    turns = np.unwrap(np.angle(h))
    return int(round((turns[0] - turns[-1]) / np.pi))


def dominant_frequency(p: Params, stn: bool = True) -> float:
    """Frequency (Hz) of the fastest growing mode, 0 if the model is stable."""
    if unstable_roots(p, stn) == 0:
        return 0.0
    f = _seen_by_stn if stn else characteristic
    re, im = np.meshgrid(np.linspace(-0.02, 0.15, 18), np.linspace(0.0, 0.6, 121))
    z = (re + 1j * im).ravel()
    h = 1e-6
    with np.errstate(all="ignore"):
        for _ in range(60):  # Newton from a grid of starting points
            fz = f(z, p)
            z = z - fz / ((f(z + h, p) - f(z - h, p)) / (2 * h))
        ok = np.isfinite(z) & (np.abs(f(z, p)) < 1e-8) & (z.imag > -1e-9) & (np.abs(z) < 2.0)
    z = z[ok]
    if not len(z) or z.real.max() <= 0:
        raise RuntimeError("no growing root found, though the winding number counts one")
    return float(z[np.argmax(z.real)].imag * 1000.0 / (2 * np.pi))


def threshold(make, hi: float = 10.0, step: float = 0.05, tol: float = 1e-4) -> float:
    """The smallest w in (0, hi] where `make(w)` (a Params) turns unstable; inf if it never does."""
    lo = 0.0
    for w in np.arange(step, hi + step / 2, step):
        if unstable_roots(make(float(w))):
            hi = float(w)
            break
        lo = float(w)
    else:
        return float("inf")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if unstable_roots(make(mid)) else (mid, hi)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- the reduced model


def reduced_boundary(T_ms: float, w_GS_w_SG: float, tau_ms: float, w_max: float = 40.0,
                     n: int = 40001) -> tuple[float, float]:
    """(w_SS, frequency in Hz) at the stability boundary for a long-loop delay T_ms.

    On the boundary z = i w, so w_SS = |a - w^2 + 2 i w| / |1 + i w| with a = w_GS w_SG + 1, and the
    delay has to supply the remaining phase. The boundary is the smallest such w_SS.
    """
    a, T = w_GS_w_SG + 1.0, T_ms / tau_ms

    def q(w):  # must equal a positive real number, w_SS
        return -(a - w * w + 2j * w) / (1 + 1j * w) * np.exp(1j * w * T)

    w = np.linspace(1e-6, w_max, n)
    v = q(w)
    s = np.nonzero((np.sign(v.imag[:-1]) != np.sign(v.imag[1:])) & (v.real[:-1] > 0) & (v.real[1:] > 0))[0]
    if not len(s):
        return float("inf"), float("nan")
    lo, hi = w[s], w[s + 1]
    side = np.sign(q(lo).imag)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        left = np.sign(q(mid).imag) == side
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    roots = 0.5 * (lo + hi)
    k = int(np.argmin(np.abs(q(roots))))
    return float(np.abs(q(roots[k]))), float(roots[k] / tau_ms * 1000.0 / (2 * np.pi))


def reduced_simulate(T_ms: float, w_SS: float, w_GS: float, w_SG: float, tau_ms: float, t_ms: float,
                     dt: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """(t, s) of Eq. 7 from s = 1, g = 0 (constant before t = 0): RK4, the delay in whole steps."""
    n, d, h = int(round(t_ms / dt)), int(round(T_ms / dt)), dt / tau_ms
    s = np.empty(n + 1)
    s[0], g = 1.0, 0.0
    past = lambda i: s[i] if i >= 0 else 1.0  # noqa: E731
    for i in range(n):
        s0, s1 = past(i - d), past(i - d + 1) if d > 0 else 0.0
        ks = kg = ds = dg = 0.0
        for c, wt in ((0.0, 1), (0.5, 2), (0.5, 2), (1.0, 1)):
            x, y = s[i] + c * h * ks, g + c * h * kg
            back = x if d == 0 else s0 + c * (s1 - s0)
            ks, kg = -w_GS * y - w_SS * back - x, w_SG * x - y
            ds, dg = ds + wt * ks, dg + wt * kg
        s[i + 1], g = s[i] + h * ds / 6, g + h * dg / 6
    return dt * np.arange(n + 1), s
