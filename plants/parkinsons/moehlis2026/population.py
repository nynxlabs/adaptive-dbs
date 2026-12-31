"""N noisy reduced Hodgkin-Huxley neurons, coupled electrically or by excitatory synapses (Section 3.2).

    electrotonic: V_i' = f_V(V_i, n_i) + (1/N) sum_j alpha_ij (V_j - V_i) + u + eta_i
    synaptic:     V_i' = f_V(V_i, n_i) + (g_syn/N) sum_{j != i} s_j (E_syn - V_i) + u + eta_i

s_j decays with tau_syn and goes up by one when V_j crosses 0 mV upwards. Euler-Maruyama. The phase and
the order parameter (Eq. 17) are the same as in the group's 2025 paper, so they come from `plants/parkinsons/zimet2025/`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from plants.parkinsons.zimet2025 import order_parameter, phases

from .neurons import cycle, reduced
from .params import ALPHA, C, E_SYN, G_SYN, I_B, N, NOISE_D, SPIKE_MV, TAU_SYN

NOISE = ("intensity_2d", "intensity_d", "per_step")


@dataclass(frozen=True)
class PopulationConfig:
    """Defaults are the paper's homogeneous population, except the last block, which is ours (README)."""

    n: int = N
    coupling: Literal["electrotonic", "synaptic"] = "electrotonic"
    alpha: float = ALPHA  # mean strength, mS/cm^2
    alpha_sd_share: float = 0.0  # SD of the strengths over their mean
    missing_share: float = 0.0  # share of the pairs with no coupling
    i_b: float = I_B  # mean baseline current, uA/cm^2
    i_b_sd: float = 0.0
    noise_d: float = NOISE_D
    # ---- ours
    noise: Literal["intensity_2d", "intensity_d", "per_step"] = "intensity_2d"
    dt_ms: float = 0.01
    symmetric: bool = True  # alpha_ij = alpha_ji
    draw_seed: int = 0  # fixes the strengths and the currents; the noise has the run's own seed

    def __post_init__(self) -> None:
        if self.noise not in NOISE or self.coupling not in ("electrotonic", "synaptic"):
            raise ValueError(f"unknown noise {self.noise!r} or coupling {self.coupling!r}")
        if self.n < 1 or self.dt_ms <= 0 or min(self.noise_d, self.alpha_sd_share, self.i_b_sd) < 0 or not 0 <= self.missing_share <= 1:
            raise ValueError("n and dt_ms must be positive, the spreads not negative and missing_share between 0 and 1")
        if self.coupling == "synaptic" and (self.alpha_sd_share or self.missing_share):
            raise ValueError("the paper's synapses are all alike: alpha_sd_share and missing_share must be 0")

    @property
    def kick(self) -> float:
        """Standard deviation of one step's voltage increment (mV)."""
        d, dt = self.noise_d, self.dt_ms
        return math.sqrt({"intensity_2d": 2.0 * d * dt, "intensity_d": d * dt, "per_step": 2.0 * d * dt * dt}[self.noise])

    def strengths(self) -> np.ndarray | None:
        """alpha_ij (row i receives from column j), or None if every pair has the same."""
        if self.alpha_sd_share == 0.0 and self.missing_share == 0.0:
            return None
        rng = np.random.default_rng([self.draw_seed, 1])
        i, j = np.triu_indices(self.n, 1)
        a = np.zeros((self.n, self.n))
        for row, col in ((i, j), (j, i)):
            s = self.alpha * (1.0 + self.alpha_sd_share * rng.standard_normal(len(i)))
            s[rng.permutation(len(i))[:round(self.missing_share * len(i))]] = 0.0
            a[row, col] = s
            if self.symmetric:
                a[col, row] = s
                break
        return a

    def currents(self) -> np.ndarray:
        """Baseline current of each neuron; the same draw, scaled, for every i_b_sd."""
        return self.i_b + self.i_b_sd * np.random.default_rng([self.draw_seed, 2]).standard_normal(self.n)


@njit(cache=True)
def _advance(v, n, s, u, kicks, dt, alpha, a, total, currents, synaptic, spikes):
    """Steps v, n and s in place under a constant u, adds to `spikes`. `a` is 0 x 0 for equal strengths; `total` is its row sums."""
    size = len(v)
    drive = np.empty(size)
    decay = math.exp(-dt / TAU_SYN)
    for k in range(kicks.shape[0]):
        if synaptic:
            open_ = s.sum()
            for i in range(size):
                drive[i] = G_SYN / size * (open_ - s[i]) * (E_SYN - v[i])
        elif len(a):
            drive[:] = 0.0
            for j in range(size):  # a's columns, stored as rows of its transpose
                for i in range(size):
                    drive[i] += a[j, i] * v[j]
            for i in range(size):
                drive[i] = (drive[i] - total[i] * v[i]) / size
        else:
            mean = v.mean()
            for i in range(size):
                drive[i] = alpha * (mean - v[i])
        for i in range(size):
            dv, dn = reduced(v[i], n[i], currents[i])
            new = v[i] + dt * (dv + (drive[i] + u) / C) + kicks[k, i]
            crossed = v[i] <= SPIKE_MV < new
            spikes[i] += crossed
            s[i] = s[i] * decay + crossed
            v[i] = new
            n[i] += dt * dn
    return v.mean()


class Population:
    """Every neuron starts at the voltage peak of the unforced cycle at the mean current, as in the paper; s starts at 0."""

    def __init__(self, config: PopulationConfig, seed: int):
        self.config = config
        self.cycle = cycle(config.i_b)
        self.v = np.full(config.n, self.cycle.peak[0])
        self.n = np.full(config.n, self.cycle.peak[1])
        self.s = np.zeros(config.n)
        self.currents = config.currents()
        a = config.strengths()
        self._a = np.zeros((0, 0)) if a is None else np.ascontiguousarray(a.T)
        self._total = np.zeros(0) if a is None else a.sum(axis=1)
        self._rng = np.random.default_rng(seed)

    def advance(self, steps: int, u: float = 0.0) -> tuple[float, np.ndarray]:
        """`steps` integration steps under a constant input u (uA/cm^2): (mean voltage, spikes per neuron)."""
        c, spikes = self.config, np.zeros(self.config.n, dtype=np.int64)
        kicks = c.kick * self._rng.standard_normal((steps, c.n))
        mean = _advance(self.v, self.n, self.s, float(u), kicks, c.dt_ms, c.alpha, self._a, self._total, self.currents,
                        c.coupling == "synaptic", spikes)
        return mean, spikes

    def order_parameter(self) -> tuple[float, int]:
        """(R, neurons without a phase) from the present state. Eq. 17 needs one period, so equal currents only."""
        if self.config.i_b_sd:
            raise ValueError("the paper defines the phase for identical neurons only")
        return order_parameter(phases(self.v, self.n, self.cycle.period_ms, self.config.i_b))
