"""Energy-optimal desynchronizing stimulus with a magnitude limit and no net charge (Moehlis, Zimet & Rajabi 2026, Section 2).

For a neuron with phase dtheta/dt = omega + Z(theta) u, find u(t), |u| <= u_max, over one duration t1 that minimises
int u^2 - beta Z'(theta) u dt (Eq. 4), brings the phase to omega t1 and has int u dt = 0 (Eq. 6). Pontryagin's principle
turns it into a boundary value problem with u = clip((beta Z' - lam1 Z - lam2)/2, -u_max, u_max), lam2 constant (Eq. 7-12),
solved by Newton shooting on lam1(0) and lam2 (Section 2.2: centred differences of 1e-6, stop below 1e-8).

We didn't find a first guess in the paper. Ours: a fixed scan of both, Newton from every promising place, the cheapest solution kept.
The integration is RK4 with a fixed step. The scan-and-keep-the-cheapest idea and the RK4 loop come from
`controllers/parkinsons/zimet2025/optimal.py`, which also solves the problem without charge balance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import brentq

from adapters.phase_response import PhaseResponse, series
from controllers.parkinsons.zimet2025 import OptimalStimulus, optimal_stimulus

EPSILON = 1e-6  # Section 2.2
STOP = 1e-8  # Section 2.2
SCAN_STEPS = 800  # integration steps per cycle while scanning


@njit(cache=True)
def _slopes(theta, lam1, lam2, omega, mean, cos, sin, beta, u_max):
    z, d, dd = series(theta, mean, cos, sin)
    u = min(u_max, max(-u_max, 0.5 * (beta * d - lam1 * z - lam2)))
    return omega + z * u, (beta * dd - lam1 * d) * u, d * u, u


@njit(cache=True)
def _shoot(lam1, lam2, omega, mean, cos, sin, beta, u_max, duration, steps):
    """theta, lam1, charge, int Z' u, int u^2 and u at every step; NaN after a step where lam1 overflows."""
    out = np.full((steps + 1, 6), np.nan)
    h = duration / steps
    th, la, ch, gr, en = 0.0, lam1, 0.0, 0.0, 0.0
    p = (lam2, omega, mean, cos, sin, beta, u_max)
    for i in range(steps + 1):
        a1, b1, c1, u1 = _slopes(th, la, *p)
        out[i, 0], out[i, 1], out[i, 2], out[i, 3], out[i, 4], out[i, 5] = th, la, ch, gr, en, u1
        if i == steps or not abs(la) < 1e12:
            break
        a2, b2, c2, u2 = _slopes(th + 0.5 * h * a1, la + 0.5 * h * b1, *p)
        a3, b3, c3, u3 = _slopes(th + 0.5 * h * a2, la + 0.5 * h * b2, *p)
        a4, b4, c4, u4 = _slopes(th + h * a3, la + h * b3, *p)
        th += h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        la += h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        ch += h / 6.0 * (u1 + 2.0 * u2 + 2.0 * u3 + u4)
        gr += h / 6.0 * (c1 + 2.0 * c2 + 2.0 * c3 + c4)
        en += h / 6.0 * (u1 * u1 + 2.0 * u2 * u2 + 2.0 * u3 * u3 + u4 * u4)
    return out


@dataclass(frozen=True)
class ChargeBalancedStimulus:
    """One cycle of the stimulus, at evenly spaced times from 0 to `duration_ms`."""

    prc: PhaseResponse
    beta: float
    u_max: float  # math.inf: no limit
    duration_ms: float
    u: np.ndarray
    theta: np.ndarray
    costate: np.ndarray  # lam1
    charge_costate: float  # lam2
    charge: np.ndarray  # int_0^t u
    growth: float  # int Z'(theta) u dt
    energy: float  # int u^2 dt
    roots: int  # solutions of the boundary value problem the scan found

    @property
    def lyapunov(self) -> float:
        """Lambda_calc (Eq. 16), per ms."""
        return self.growth / self.duration_ms

    @property
    def cost(self) -> float:
        """Eq. 4."""
        return self.energy - self.beta * self.growth

    @property
    def times_ms(self) -> np.ndarray:
        return np.linspace(0.0, self.duration_ms, len(self.u))


def _newton(miss, c: np.ndarray, tries: int = 40) -> np.ndarray | None:
    """Section 2.2's iteration, with the step halved while it doesn't help. None if it doesn't get below STOP."""
    g = miss(c)
    for _ in range(tries):
        size = np.linalg.norm(g)
        if not np.isfinite(size):
            return None
        if size < STOP:
            return c
        jac = np.column_stack([(miss(c + e) - miss(c - e)) / (2.0 * EPSILON) for e in EPSILON * np.eye(2)])
        if not np.isfinite(jac).all() or abs(np.linalg.det(jac)) < 1e-14:
            return None
        step = np.linalg.solve(jac, -g)
        for _ in range(12):
            new = miss(c + step)
            if np.linalg.norm(new) < size:  # False for NaN
                break
            step = 0.5 * step
        else:
            return None
        c, g = c + step, new
    return None


def charge_balanced_stimulus(prc: PhaseResponse, beta: float, u_max: float = math.inf, *, duration_ms: float | None = None,
                             steps: int = 4000, scan: int = 41) -> ChargeBalancedStimulus:
    """The stimulus for one neuron. `duration_ms` defaults to the unforced period, as in the paper (t1 = T)."""
    if not beta > 0 or not u_max > 0:
        raise ValueError("beta and u_max must be positive")
    duration = prc.period_ms if duration_ms is None else float(duration_ms)
    args = (prc.omega, prc.mean, prc.cos, prc.sin, float(beta), float(u_max), duration)

    def miss(c, n=steps):
        end = _shoot(c[0], c[1], *args, n)[-1]
        return np.array([end[0] - prc.omega * duration, end[2]])

    # lam1 matters where lam1 Z is comparable to beta Z'. For u to change sign, |lam2| can't pass max |beta Z' - lam1 Z|.
    z, d, _ = np.abs(prc.evaluate(np.linspace(0.0, 2.0 * math.pi, 2001))).max(axis=1)
    x = np.sinh(5.0 * np.linspace(-1.0, 1.0, scan)) / math.sinh(5.0)
    lam1, lam2 = 4.0 * beta * d / z * x, 5.0 * beta * d * x
    g = np.array([[miss((a, b), SCAN_STEPS) for b in lam2] for a in lam1])

    # start from every grid cell where both misses change sign, and from the ten nearest misses
    corners = np.stack([g[:-1, :-1], g[1:, :-1], g[:-1, 1:], g[1:, 1:]])
    both = ((corners.min(axis=0) <= 0.0) & (corners.max(axis=0) >= 0.0)).all(axis=-1)
    starts = [(0.5 * (lam1[i] + lam1[i + 1]), 0.5 * (lam2[j] + lam2[j + 1])) for i, j in np.argwhere(both)]
    size = np.nan_to_num(np.hypot(g[..., 0], z * g[..., 1]), nan=np.inf)
    starts += [(lam1[i], lam2[j]) for i, j in zip(*np.unravel_index(np.argsort(size, axis=None)[:10], size.shape), strict=True)]

    found: list[np.ndarray] = []
    for s in starts:
        c = _newton(lambda v: miss(v, SCAN_STEPS), np.array(s))
        if c is not None and not any(np.allclose(c, f, rtol=1e-4, atol=1e-4) for f in found):
            found.append(c)
    roots = [c for c in (_newton(miss, f) for f in found) if c is not None]
    if not roots:
        raise RuntimeError(f"shooting found no solution (beta = {beta}, u_max = {u_max})")
    runs = [_shoot(c[0], c[1], *args, steps) for c in roots]
    k = min(range(len(runs)), key=lambda i: runs[i][-1, 4] - beta * runs[i][-1, 3])
    r = runs[k]
    return ChargeBalancedStimulus(prc, float(beta), float(u_max), duration, r[:, 5].copy(), r[:, 0].copy(), r[:, 1].copy(),
                                  float(roots[k][1]), r[:, 2].copy(), float(r[-1, 3]), float(r[-1, 4]), len(roots))


def matched_without_charge_balance(balanced: ChargeBalancedStimulus, *, tolerance: float = 1e-9) -> OptimalStimulus:
    """The optimum without charge balance whose Lambda_calc equals `balanced`'s, found by changing beta (Section 3.1).

    beta is looked for outwards from `balanced.beta`, up to a factor of three.
    """
    def solve(beta: float) -> OptimalStimulus:
        return optimal_stimulus(balanced.prc, beta, balanced.u_max, duration_ms=balanced.duration_ms, steps=len(balanced.u) - 1)

    def miss(beta: float) -> float:
        return solve(beta).lyapunov - balanced.lyapunov

    # walk out from the balanced beta: far from it the boundary value problem may have no solution at all
    here, there = balanced.beta, balanced.beta
    f0 = f = miss(here)
    while f0 * f > 0.0:
        here, there = there, there * (0.95 if f0 > 0.0 else 1.05)
        if not 1.0 / 3.0 < there / balanced.beta < 3.0:
            raise RuntimeError(f"no beta within a factor 3 of {balanced.beta} matches Lambda_calc = {balanced.lyapunov}")
        f = miss(there)
    out = solve(there if f == 0.0 else brentq(miss, min(here, there), max(here, there), xtol=1e-10, rtol=1e-12))
    if abs(out.lyapunov - balanced.lyapunov) > tolerance:
        raise RuntimeError(f"Lambda_calc jumps at beta = {out.beta}: {out.lyapunov} against {balanced.lyapunov}")
    return out
