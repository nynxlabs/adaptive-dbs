"""The model linearized about its fixed point: an independent check on the simulation.

With small noise the voltages are a linear system driven by white noise, whose spectrum has a closed
form. The tests hold the simulator to it. It also says, without simulating, whether a slope R gives a
stable fixed point (noise-driven rhythm) or an unstable one (self-sustained rhythm).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import root
from scipy.special import expit

from .model import CBGT
from .params import SOURCE_POP


def _couplings(m: CBGT):
    """(target pop, source pop, gain Hz, delay s) for every connection."""
    t, s, g = m._local
    tn, sn, gn, lag, pop = m._net
    return (np.concatenate([t, pop]), np.concatenate([s, np.array(SOURCE_POP)[sn]]),
            np.concatenate([g, gn]), np.concatenate([np.zeros(len(g)), lag * m.h]))


def fixed_point(m: CBGT) -> np.ndarray:
    """v* with v_i = tau_i sum_j G_ij S_i(v_j)."""
    t, s, g, _ = _couplings(m)

    def residual(v):
        d = np.bincount(t, g * (expit(m.slope[t] * v[s]) - m.offset), 9)
        return v - m.p.tau_s * d

    for start in (np.zeros(9), np.ones(9), -np.ones(9)):
        sol = root(residual, start, tol=1e-12)
        if np.abs(residual(sol.x)).max() < 1e-8:
            return sol.x
    raise ArithmeticError("no fixed point found")


def _loop(m: CBGT, w: np.ndarray, v: np.ndarray) -> np.ndarray:
    """L(i w): v = L v + noise, one 9 x 9 matrix per angular frequency."""
    t, s, g, d = _couplings(m)
    q = expit(m.slope[t] * v[s])
    k = g * m.slope[t] * q * (1 - q)
    out = np.zeros((len(w), 9, 9), complex)
    for i, j, kij, dij in zip(t, s, k, d):
        out[:, i, j] += kij * np.exp(-1j * w * dij) * m.p.tau_s[i] / (1 + 1j * w * m.p.tau_s[i]) ** 2
    return out


def psd(m: CBGT, f_hz: np.ndarray) -> np.ndarray:
    """One-sided power spectral density of all nine voltages, (len(f), 9), units^2 / Hz."""
    w = 2 * np.pi * np.asarray(f_hz, float)
    transfer = np.linalg.inv(np.eye(9) - _loop(m, w, fixed_point(m)))
    inp = m.noise_sd * m.p.tau_s / (1 + 1j * w[:, None] * m.p.tau_s) ** 2
    return 2 * (np.abs(transfer * inp[:, None, :]) ** 2).sum(-1)


def unstable_roots(m: CBGT, f_max_hz: float = 2000.0, n: int = 20_001) -> int:
    """How many characteristic roots have a positive real part (Nyquist: 0 = stable fixed point)."""
    w = 2 * np.pi * np.linspace(0, f_max_hz, n)
    det = np.linalg.det(np.eye(9) - _loop(m, w, fixed_point(m)))
    turns = np.unwrap(np.angle(det))
    return int(np.rint(-(turns[-1] - turns[0]) / np.pi))


