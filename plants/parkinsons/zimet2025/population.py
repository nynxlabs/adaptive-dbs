"""The coupled, noisy population of reduced Hodgkin-Huxley neurons and its order parameter (Section 3.2).

dV_i/dt = f_V + alpha (mean(V) - V_i) + u(t) + eta_i(t), dn_i/dt = f_n. Euler-Maruyama; the scheme and step are
ours. noise="white" reads eta as white noise of intensity 2D (increments sqrt(2 D dt)); "per_step" takes
eta = sqrt(2D) N(0,1) literally, a fresh value held over each step.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numba import njit

from .neurons import Cycle, cycle, reduced
from .params import COUPLING, I_B, N, NOISE_D, SPIKE_MV

PHASE_DT_MS = 0.01
PHASE_LIMIT_PERIODS = 3.0


@lru_cache(maxsize=8)
def reduced_cycle(i_b: float = I_B) -> Cycle:
    return cycle("reduced", i_b)


@dataclass(frozen=True)
class PopulationConfig:
    n: int = N
    coupling: float = COUPLING
    noise_d: float = NOISE_D
    i_b: float = I_B
    dt_ms: float = 0.01  # ours
    noise: Literal["white", "per_step"] = "white"

    def __post_init__(self) -> None:
        if self.noise not in ("white", "per_step"):
            raise ValueError(f"unknown noise {self.noise!r}")
        if self.n < 1 or self.noise_d < 0 or not self.dt_ms > 0:
            raise ValueError("n, noise_d and dt_ms must be positive (noise_d may be 0)")

    @property
    def kick(self) -> float:
        """Standard deviation of one step's voltage increment (mV)."""
        scale = np.sqrt(self.dt_ms) if self.noise == "white" else self.dt_ms
        return float(np.sqrt(2.0 * self.noise_d) * scale)


@njit(cache=True)
def _advance(v, n, u, kicks, dt, coupling, i_b, spike_mv):
    """Steps v and n in place under a constant u. Returns the mean voltage at the end and the spikes per neuron."""
    spikes = np.zeros(len(v), dtype=np.int64)
    for k in range(kicks.shape[0]):
        mean = v.mean()
        for i in range(len(v)):
            dv, dn = reduced(v[i], n[i], i_b)
            new = v[i] + dt * (dv + coupling * (mean - v[i]) + u) + kicks[k, i]
            spikes[i] += v[i] <= spike_mv < new
            v[i] = new
            n[i] += dt * dn
    return v.mean(), spikes


class Population:
    """All neurons start at the voltage peak of the unforced cycle, as in the paper."""

    def __init__(self, config: PopulationConfig, seed: int):
        self.config = config
        self.cycle = reduced_cycle(config.i_b)
        self.v = np.full(config.n, self.cycle.peak[0])
        self.n = np.full(config.n, self.cycle.peak[1])
        self._rng = np.random.default_rng(seed)

    def advance(self, steps: int, u: float = 0.0) -> tuple[float, np.ndarray]:
        """`steps` integration steps under a constant input u (uA/cm^2): (mean voltage, spikes per neuron)."""
        c = self.config
        kicks = c.kick * self._rng.standard_normal((steps, c.n))
        return _advance(self.v, self.n, float(u), kicks, c.dt_ms, c.coupling, c.i_b, SPIKE_MV)

    def order_parameter(self) -> tuple[float, int]:
        """(R, neurons without a phase), from each neuron's present state."""
        return order_parameter(phases(self.v, self.n, self.cycle.period_ms, self.config.i_b))


@njit(cache=True)
def _time_to_spike(v, n, i_b, dt, limit, spike_mv):
    """Time until the next voltage peak above spike_mv of the isolated neuron (RK4), NaN if none before `limit`."""
    t, dv0 = 0.0, reduced(v, n, i_b)[0]
    while t < limit:
        a1, b1 = reduced(v, n, i_b)
        a2, b2 = reduced(v + 0.5 * dt * a1, n + 0.5 * dt * b1, i_b)
        a3, b3 = reduced(v + 0.5 * dt * a2, n + 0.5 * dt * b2, i_b)
        a4, b4 = reduced(v + dt * a3, n + dt * b3, i_b)
        v += dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        n += dt / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        dv = reduced(v, n, i_b)[0]
        if dv0 > 0.0 >= dv and v > spike_mv:
            return t + dt * dv0 / (dv0 - dv)
        dv0 = dv
        t += dt
    return np.nan


@njit(cache=True)
def _times_to_spike(v, n, i_b, dt, limit, spike_mv):
    return np.array([_time_to_spike(v[i], n[i], i_b, dt, limit, spike_mv) for i in range(len(v))])


def phases(v: np.ndarray, n: np.ndarray, period_ms: float, i_b: float = I_B) -> np.ndarray:
    """Eq. 16: theta = 2 pi (1 - t_s / T), wrapped to [0, 2 pi); NaN for a neuron that doesn't spike in three periods."""
    t = _times_to_spike(v, n, i_b, PHASE_DT_MS, PHASE_LIMIT_PERIODS * period_ms, SPIKE_MV)
    return np.mod(2.0 * np.pi * (1.0 - t / period_ms), 2.0 * np.pi)


def order_parameter(theta: np.ndarray) -> tuple[float, int]:
    """Eq. 15 over the neurons that have a phase, and how many don't."""
    ok = np.isfinite(theta)
    return (float(np.abs(np.exp(1j * theta[ok]).mean())) if ok.any() else float("nan")), int((~ok).sum())
