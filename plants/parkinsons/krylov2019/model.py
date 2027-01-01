"""The two globally coupled ensembles, Eq. (1) and (2), with fixed-step fourth-order Runge-Kutta.

The mean field X is recomputed at every Runge-Kutta stage. The stimulation C is constant within a
step, because every pulse time is a whole number of steps.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from .params import EnsembleParams

# Lets the compiler vectorize the sums. A run repeats exactly on one machine; another CPU may round
# the sums differently.
_FAST = {"reassoc", "contract"}


@nb.njit(cache=True, fastmath=_FAST)
def _bvdp(s, cur, eps, dt, c, xs, ys):
    """Eq. (1). `s` is (2, N), changed in place; writes the mean fields after each step."""
    n = s.shape[1]
    x, y = s[0], s[1]
    px, py, sx, sy = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    w = np.array([1.0, 2.0, 2.0, 1.0]) * dt / 6
    nxt = np.array([0.5, 0.5, 1.0, 0.0]) * dt
    for i in range(len(c)):
        px[:], py[:], sx[:], sy[:] = x, y, x, y
        for k in range(4):
            m = 0.0
            for j in range(n):
                m += px[j]
            drive = eps * m / n + c[i]
            wk, hk = w[k], nxt[k]
            for j in range(n):
                a, b = px[j], py[j]
                dx = a - a * a * a / 3 - b + cur[j] + drive
                dy = 0.1 * (a - 0.8 * b + 0.7)
                sx[j] += wk * dx
                sy[j] += wk * dy
                px[j] = x[j] + hk * dx
                py[j] = y[j] + hk * dy
        x[:], y[:] = sx, sy
        mx = my = 0.0
        for j in range(n):
            mx += x[j]
            my += y[j]
        xs[i], ys[i] = mx / n, my / n


@nb.njit(cache=True, fastmath=_FAST)
def _hr(s, cur, eps, dt, c, xs, ys):
    """Eq. (2). `s` is (3, N)."""
    n = s.shape[1]
    x, y, z = s[0], s[1], s[2]
    px, py, pz = np.empty(n), np.empty(n), np.empty(n)
    sx, sy, sz = np.empty(n), np.empty(n), np.empty(n)
    w = np.array([1.0, 2.0, 2.0, 1.0]) * dt / 6
    nxt = np.array([0.5, 0.5, 1.0, 0.0]) * dt
    for i in range(len(c)):
        px[:], py[:], pz[:], sx[:], sy[:], sz[:] = x, y, z, x, y, z
        for k in range(4):
            m = 0.0
            for j in range(n):
                m += px[j]
            drive = eps * m / n + c[i]
            wk, hk = w[k], nxt[k]
            for j in range(n):
                a, b, d = px[j], py[j], pz[j]
                dx = 3 * a * a - a * a * a + b - d + cur[j] + drive
                dy = 1 - 5 * a * a - b
                dz = 0.006 * (4 * (a + 1.56) - d)
                sx[j] += wk * dx
                sy[j] += wk * dy
                sz[j] += wk * dz
                px[j] = x[j] + hk * dx
                py[j] = y[j] + hk * dy
                pz[j] = z[j] + hk * dz
        x[:], y[:], z[:] = sx, sy, sz
        mx = my = 0.0
        for j in range(n):
            mx += x[j]
            my += y[j]
        xs[i], ys[i] = mx / n, my / n


_RUN = {"bvdp": _bvdp, "hr": _hr}


def draw(p: EnsembleParams, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(currents I_k, initial state). The currents follow the paper; the initial state is our choice:
    wide enough that the units start out of step."""
    cur = rng.normal(p.i_mean, p.i_sd, p.n)
    return cur, initial_state(p, rng)


def initial_state(p: EnsembleParams, rng: np.random.Generator) -> np.ndarray:
    if p.kind == "bvdp":
        return rng.uniform(-1.0, 1.0, (2, p.n))
    x = rng.uniform(-1.5, 1.5, p.n)
    return np.stack([x, 1 - 5 * x * x, rng.uniform(2.75, 3.25, p.n)])


class Ensemble:
    """One population, stepped with a given stimulation. Same seed, same run."""

    def __init__(self, params: EnsembleParams, seed: int):
        self.params = params
        self.currents, self.state = draw(params, np.random.default_rng(seed))

    def advance(self, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One Runge-Kutta step per entry of `c`. Returns the mean fields X and Y after each."""
        c = np.asarray(c, dtype=float)
        xs, ys = np.empty(len(c)), np.empty(len(c))
        p = self.params
        _RUN[p.kind](self.state, self.currents, p.eps, p.dt, c, xs, ys)
        return xs, ys
