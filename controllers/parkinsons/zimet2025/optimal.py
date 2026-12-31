"""Energy-optimal desynchronizing stimulus with a magnitude limit (Zimet, Rajabi & Moehlis 2025, Section 2.1).

For a neuron with phase dtheta/dt = omega + Z(theta) u, find u(t), |u| <= u_max, over one duration t1 that
minimises int u^2 - beta Z'(theta) u dt and brings the phase to omega t1 (Eq. 4, 5). Pontryagin's principle
turns it into a boundary value problem in theta and the co-state lambda (Eq. 7, 8) with
u = clip((beta Z' - lambda Z)/2, -u_max, u_max) (Eq. 10, 11), solved here by shooting on lambda(0).

We found no numerics for this in the paper. Ours: RK4, a fixed scan of lambda(0), every root refined, the cheapest one kept.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import brentq

from adapters.phase_response import PhaseResponse, series


@njit(cache=True)
def _slopes(theta, lam, omega, mean, cos, sin, beta, u_max):
    z, d, dd = series(theta, mean, cos, sin)
    u = min(u_max, max(-u_max, 0.5 * (beta * d - lam * z)))
    return omega + z * u, (beta * dd - lam * d) * u, d * u, u


@njit(cache=True)
def _shoot(lam0, omega, mean, cos, sin, beta, u_max, duration, steps):
    """theta, lambda, int Z' u and int u^2 at every step, and u; NaN-free up to where lambda overflows."""
    out = np.full((steps + 1, 5), np.nan)
    h = duration / steps
    th, la, gr, en = 0.0, lam0, 0.0, 0.0
    for i in range(steps + 1):
        a1, b1, c1, u1 = _slopes(th, la, omega, mean, cos, sin, beta, u_max)
        out[i, 0], out[i, 1], out[i, 2], out[i, 3], out[i, 4] = th, la, gr, en, u1
        if i == steps or not abs(la) < 1e12:
            break
        a2, b2, c2, u2 = _slopes(th + 0.5 * h * a1, la + 0.5 * h * b1, omega, mean, cos, sin, beta, u_max)
        a3, b3, c3, u3 = _slopes(th + 0.5 * h * a2, la + 0.5 * h * b2, omega, mean, cos, sin, beta, u_max)
        a4, b4, c4, u4 = _slopes(th + h * a3, la + h * b3, omega, mean, cos, sin, beta, u_max)
        th += h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        la += h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        gr += h / 6.0 * (c1 + 2.0 * c2 + 2.0 * c3 + c4)
        en += h / 6.0 * (u1 * u1 + 2.0 * u2 * u2 + 2.0 * u3 * u3 + u4 * u4)
    return out


@dataclass(frozen=True)
class OptimalStimulus:
    """One cycle of the stimulus, at evenly spaced times from 0 to `duration_ms`."""

    prc: PhaseResponse
    beta: float
    u_max: float  # math.inf: no limit
    duration_ms: float
    u: np.ndarray
    theta: np.ndarray
    costate: np.ndarray
    growth: float  # int Z'(theta) u dt
    energy: float  # int u^2 dt
    roots: int  # solutions of the boundary value problem the scan found

    @property
    def lyapunov(self) -> float:
        """Lambda_calc (Eq. 14), per ms."""
        return self.growth / self.duration_ms

    @property
    def cost(self) -> float:
        """Eq. 4."""
        return self.energy - self.beta * self.growth

    @property
    def times_ms(self) -> np.ndarray:
        return np.linspace(0.0, self.duration_ms, len(self.u))


def optimal_stimulus(prc: PhaseResponse, beta: float, u_max: float = math.inf, *, duration_ms: float | None = None,
                     steps: int = 4000, scan: int = 201) -> OptimalStimulus:
    """The stimulus for one neuron. `duration_ms` defaults to the unforced period, as in the paper (t1 = T)."""
    if not beta > 0 or not u_max > 0:
        raise ValueError("beta and u_max must be positive")
    duration = prc.period_ms if duration_ms is None else float(duration_ms)
    args = (prc.omega, prc.mean, prc.cos, prc.sin, float(beta), float(u_max), duration, int(steps))
    target = prc.omega * duration

    def miss(lam0: float) -> float:
        return _shoot(lam0, *args)[-1, 0] - target

    # lambda matters where lambda Z is comparable to beta Z'; the grid is denser near 0
    z, d, _ = np.abs(prc.evaluate(np.linspace(0.0, 2.0 * math.pi, 2001))).max(axis=1)
    x = np.linspace(-1.0, 1.0, scan)
    grid = 4.0 * beta * d / z * np.sinh(5.0 * x) / math.sinh(5.0)
    f = np.array([miss(v) for v in grid])
    roots = [float(v) for v, e in zip(grid, f, strict=True) if e == 0.0]
    for i in np.flatnonzero(f[:-1] * f[1:] < 0.0):
        roots.append(brentq(miss, grid[i], grid[i + 1], xtol=1e-14, rtol=1e-14))
    if not roots:
        raise RuntimeError(f"shooting found no solution (beta = {beta}, u_max = {u_max})")
    runs = [_shoot(r, *args) for r in roots]
    best = min(runs, key=lambda r: r[-1, 3] - beta * r[-1, 2])
    return OptimalStimulus(prc, float(beta), float(u_max), duration, best[:, 4].copy(), best[:, 0].copy(),
                           best[:, 1].copy(), float(best[-1, 2]), float(best[-1, 3]), len(roots))
