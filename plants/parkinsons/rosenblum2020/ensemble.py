"""The two globally coupled ensembles of Rosenblum 2020: Bonhoeffer-van der Pol (Eq. 1) and Roessler (Eq. 10).

The pulse P(t) enters the x equation times cos(psi) and the y equation times sin(psi). Fourth-order Runge-Kutta with
a fixed step; P is constant over a step, and the mean field X is taken afresh at every stage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from . import params as p

Model = Literal["bvp", "rossler"]


@dataclass(frozen=True)
class EnsembleConfig:
    """`psi` (rad) is the direction the pulses push in. `EnsembleConfig.bvp()` and `.rossler()` fill in the paper's rest."""

    model: Model
    n: int
    coupling: float
    psi: float
    dt: float

    def __post_init__(self) -> None:
        if self.model not in ("bvp", "rossler"):
            raise ValueError(f"unknown model {self.model!r}")
        if self.n < 1 or not self.dt > 0:
            raise ValueError("n must be at least 1 and dt positive")

    @classmethod
    def bvp(cls, *, psi: float, n: int = p.BVP_N, coupling: float = p.BVP_COUPLING, dt: float = p.BVP_DT):
        return cls("bvp", n, coupling, psi, dt)

    @classmethod
    def rossler(cls, *, psi: float, n: int = p.ROSSLER_N, coupling: float = p.ROSSLER_COUPLING,
                dt: float = p.ROSSLER_DT):
        return cls("rossler", n, coupling, psi, dt)


@njit(cache=True, fastmath={"reassoc", "contract", "nsz"})
def _mean(v):
    total = 0.0
    for i in range(v.size):
        total += v[i]
    return total / v.size


@njit(cache=True)
def _bvp_rate(s, k, drive, coupling, px, py):
    x, y, kx, ky = s[0], s[1], k[0], k[1]
    field = coupling * _mean(x) + px
    for i in range(x.size):
        kx[i] = x[i] - x[i] * x[i] * x[i] / 3.0 - y[i] + drive[i] + field
        ky[i] = p.BVP_RATE * (x[i] - p.BVP_DAMP * y[i] + p.BVP_OFFSET) + py


@njit(cache=True)
def _rossler_rate(s, k, drive, coupling, px, py):
    x, y, z, kx, ky, kz = s[0], s[1], s[2], k[0], k[1], k[2]
    field = coupling * _mean(x) + px
    for i in range(x.size):
        kx[i] = -drive[i] * y[i] - z[i] + field
        ky[i] = drive[i] * x[i] + p.ROSSLER_A * y[i] + py
        kz[i] = p.ROSSLER_B + z[i] * (x[i] - p.ROSSLER_C)


def _stepper(rate):
    @njit
    def run(s, work, drive, coupling, px, py, dt, steps, every):
        """`steps` RK4 steps in place; returns (X, Y) after every `every` steps. `work` is scratch, (3, *s.shape)."""
        out = np.empty((steps // every, 2))
        k, total, probe = work[0], work[1], work[2]
        for i in range(steps):
            for stage in range(4):
                rate(s if stage == 0 else probe, k, drive, coupling, px, py)
                weight = dt / 6.0 if stage in (0, 3) else dt / 3.0
                ahead = dt if stage == 2 else 0.5 * dt
                for v in range(s.shape[0]):
                    sv, kv, tv, pv = s[v], k[v], total[v], probe[v]
                    if stage == 0:
                        for j in range(sv.size):
                            tv[j] = sv[j] + weight * kv[j]
                            pv[j] = sv[j] + ahead * kv[j]
                    elif stage < 3:
                        for j in range(sv.size):
                            tv[j] += weight * kv[j]
                            pv[j] = sv[j] + ahead * kv[j]
                    else:
                        for j in range(sv.size):
                            sv[j] = tv[j] + weight * kv[j]
            if (i + 1) % every == 0:
                out[(i + 1) // every - 1, 0] = _mean(s[0])
                out[(i + 1) // every - 1, 1] = _mean(s[1])
        return out
    return run


_RUN = {"bvp": _stepper(_bvp_rate), "rossler": _stepper(_rossler_rate)}


class Ensemble:
    """State `(variables, n)` and each oscillator's own parameter, both drawn from `seed`."""

    def __init__(self, config: EnsembleConfig, seed: int):
        self.config = config
        rng = np.random.default_rng(seed)
        bvp = config.model == "bvp"
        mean, sd = (p.BVP_I_MEAN, p.BVP_I_SD) if bvp else (p.ROSSLER_OMEGA_MEAN, p.ROSSLER_OMEGA_SD)
        self.drive = rng.normal(mean, sd, config.n)  # I_k, or omega_k
        self.state = np.array([rng.uniform(lo, hi, config.n) for lo, hi in (p.BVP_START if bvp else p.ROSSLER_START)])
        self._work = np.empty((3, *self.state.shape))

    def mean_field(self) -> np.ndarray:
        return self.state[:2].mean(axis=1)

    def advance(self, steps: int, pulse: float = 0.0, every: int = 1) -> np.ndarray:
        """`steps` integration steps under a constant P = `pulse`: rows (X, Y), one per `every` steps."""
        c = self.config
        out = _RUN[c.model](self.state, self._work, self.drive, c.coupling, pulse * math.cos(c.psi), pulse * math.sin(c.psi),
                            c.dt, steps, every)
        if not np.isfinite(self.state).all():
            raise FloatingPointError(f"the {c.model} ensemble diverged")
        return out
