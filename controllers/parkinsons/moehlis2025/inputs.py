"""One cycle of desynchronizing stimulus from a phase response curve (Moehlis, Zimet & Rajabi 2025, §II).

- `optimal`: u*, the minimizer of int u^2 - beta Z'(theta) u dt that takes theta from 0 to 2 pi in one period (Eq. 7-9);
- `first`: u1* = (beta/2) Z'(omega t) (Eq. 11);
- `second`: u2* = (beta/2) Z' - (beta^2 / 8 omega) Z'^2 Z at omega t (Eq. 15).

`cycle_inputs` gives all three, the approximations scaled to u*'s energy. A negative beta synchronizes instead (§V).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import brentq

from adapters.fourier_prc import FourierPRC

STEPS = 4000        # RK4 steps per period (ours)
SCAN = 801          # lambda(0) values tried (ours)
SCAN_STEPS = 1000


@njit(cache=True)
def _lookup(tab, theta):
    """Z, Z', Z'' at theta by cubic Hermite interpolation in `FourierPRC.table()`."""
    n = tab.shape[1]
    h = 2 * np.pi / n
    x = theta / h
    j = np.floor(x)
    s = x - j
    i = int(j) % n
    k = (i + 1) % n
    a, b = (1 + 2 * s) * (1 - s) ** 2, s * (1 - s) ** 2 * h
    c, d = s * s * (3 - 2 * s), s * s * (s - 1) * h
    return (a * tab[0, i] + b * tab[1, i] + c * tab[0, k] + d * tab[1, k],
            a * tab[1, i] + b * tab[2, i] + c * tab[1, k] + d * tab[2, k],
            a * tab[2, i] + b * tab[3, i] + c * tab[2, k] + d * tab[3, k])


@njit(cache=True)
def _field(tab, omega, beta, th, lam):
    """theta', lam' and u (Eq. 7-9)."""
    z, z1, z2 = _lookup(tab, th)
    u = (beta * z1 + lam * z) / 2
    return z * u + omega, -u * (beta * z2 + lam * z1), u


@njit(cache=True)
def _shoot(tab, omega, beta, lam0, steps, path):
    """RK4 from (0, lam0) over one period. Fills `path` with (theta, lam, u) if it has room. Returns theta(T), NaN if it blows up."""
    dt = 2 * np.pi / omega / steps
    th, lam = 0.0, lam0
    for k in range(steps + 1):
        a1, b1, u = _field(tab, omega, beta, th, lam)
        if path.shape[0] > k:
            path[k, 0], path[k, 1], path[k, 2] = th, lam, u
        if k == steps:
            break
        a2, b2, _ = _field(tab, omega, beta, th + dt / 2 * a1, lam + dt / 2 * b1)
        a3, b3, _ = _field(tab, omega, beta, th + dt / 2 * a2, lam + dt / 2 * b2)
        a4, b4, _ = _field(tab, omega, beta, th + dt * a3, lam + dt * b3)
        th += dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        lam += dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        if not (abs(th) < 1e3 and abs(lam) < 1e9):
            return np.nan
    return th


@dataclass(frozen=True)
class Optimal:
    """u* sampled at `t` = 0 .. T, with its phase, multiplier, energy, cost, and how many roots the scan found."""

    t: np.ndarray
    u: np.ndarray
    theta: np.ndarray
    lam: np.ndarray
    energy: float
    cost: float
    roots: int


def _trapezoid(y: np.ndarray, t: np.ndarray) -> float:
    return float(np.sum((y[1:] + y[:-1]) * np.diff(t)) / 2)


def optimal(prc: FourierPRC, omega: float, beta: float, steps: int = STEPS) -> Optimal:
    """Scan lambda(0), refine each crossing of theta(T) = 2 pi, keep the lowest cost (our choices)."""
    tab, none = prc.table(), np.empty((0, 3))
    z, z1 = np.abs(tab[0]).max(), np.abs(tab[1]).max()
    span = beta**2 * z1**2 / omega + 2 * abs(beta) * z1 / z   # four times Eq. 14's largest value, plus the size at which lam Z rivals beta Z'
    grid = np.linspace(-span, span, SCAN)
    miss = np.array([_shoot(tab, omega, beta, g, SCAN_STEPS, none) for g in grid]) - 2 * np.pi
    t = np.linspace(0, 2 * np.pi / omega, steps + 1)

    def f(lam0: float) -> float:
        return _shoot(tab, omega, beta, lam0, steps, none) - 2 * np.pi

    found: list[Optimal] = []
    for i in range(SCAN - 1):
        if not (np.isfinite(miss[i : i + 2]).all() and miss[i] * miss[i + 1] <= 0):
            continue
        lo, hi = f(grid[i]), f(grid[i + 1])
        if not np.isfinite(lo * hi) or lo * hi > 0:
            continue
        root = grid[i] if lo == 0 else brentq(f, grid[i], grid[i + 1], xtol=1e-13, rtol=1e-14)
        path = np.empty((steps + 1, 3))
        if not abs(_shoot(tab, omega, beta, root, steps, path) - 2 * np.pi) < 1e-6:
            continue  # a jump, not a root
        th, lam, u = path.T
        energy = _trapezoid(u**2, t)
        found.append(Optimal(t, u, th, lam, energy, energy - beta * _trapezoid(prc(th, 1) * u, t), 0))
    if not found:
        raise RuntimeError(f"no lambda(0) in +-{span:.3g} brings theta to 2 pi at beta = {beta}")
    best = min(found, key=lambda o: o.cost)
    return Optimal(best.t, best.u, best.theta, best.lam, best.energy, best.cost, len(found))


def first(prc: FourierPRC, omega: float, beta: float, t: np.ndarray) -> np.ndarray:
    """Eq. 11, unscaled."""
    return beta / 2 * prc(omega * t, 1)


def second(prc: FourierPRC, omega: float, beta: float, t: np.ndarray) -> np.ndarray:
    """Eq. 15, unscaled."""
    z, z1 = prc(omega * t), prc(omega * t, 1)
    return beta / 2 * z1 - beta**2 / (8 * omega) * z1**2 * z


def cycle_inputs(prc: FourierPRC, omega: float, beta: float, *, rescale: bool = True, steps: int = STEPS) -> tuple[Optimal, dict[str, np.ndarray]]:
    """`(optimal, {"u_star", "u1", "u2"})`, all sampled at `optimal.t`. `rescale=False` leaves Eq. 11 and 15 as they are."""
    best = optimal(prc, omega, beta, steps)
    out = {"u_star": best.u}
    for name, fn in (("u1", first), ("u2", second)):
        u = fn(prc, omega, beta, best.t)
        out[name] = u * np.sqrt(best.energy / _trapezoid(u**2, best.t)) if rescale else u
    return best, out
