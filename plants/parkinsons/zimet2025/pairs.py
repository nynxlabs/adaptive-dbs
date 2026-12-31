"""Two identical phase neurons under one repeated stimulus (Section 3.1, Eq. 1).

A cycle of the stimulus starts whenever neuron 1 spikes (theta_1 = 0). The optimal stimulus brings neuron 1
back to theta = 2 pi exactly when it ends, so the cycles follow each other without a gap; a stimulus that
doesn't do that is refused.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from adapters.phase_response import PhaseResponse, series

CLOSES = 1e-3  # rad: how far from 2 pi neuron 1 may end a cycle
MAX_CYCLES = 100


@njit(cache=True)
def _cycle(phi, u, h, omega, mean, cos, sin):
    """phi at every other sample of u over one cycle, and neuron 1's last phase. RK4 with step 2h."""
    m = (len(u) - 1) // 2
    out = np.empty(m + 1)
    a, b = 0.0, phi
    out[0] = phi
    for i in range(m):
        u0, u1, u2 = u[2 * i], u[2 * i + 1], u[2 * i + 2]
        x = np.empty(2)
        for j, y in enumerate((a, b)):
            k1 = omega + series(y, mean, cos, sin)[0] * u0
            k2 = omega + series(y + h * k1, mean, cos, sin)[0] * u1
            k3 = omega + series(y + h * k2, mean, cos, sin)[0] * u1
            k4 = omega + series(y + 2.0 * h * k3, mean, cos, sin)[0] * u2
            x[j] = y + h / 3.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        a, b = x[0], x[1]
        out[i + 1] = b - a
    return out, a


@dataclass(frozen=True)
class PairRun:
    t_ms: np.ndarray
    phi: np.ndarray  # theta_2 - theta_1, rad
    cycles: int

    def fitted_exponent(self) -> float:
        """Lambda_fit: slope of the least-squares line through log(phi) over the first half of the run (Section 3.1)."""
        keep = self.t_ms <= 0.5 * self.t_ms[-1]
        return float(np.polyfit(self.t_ms[keep], np.log(self.phi[keep]), 1)[0])


def run_pair(prc: PhaseResponse, u: np.ndarray, duration_ms: float, phi0: float, cycles: int | None = None) -> PairRun:
    """`u`: one cycle, evenly sampled over [0, duration], an odd number of samples. `cycles=None` runs until phi
    stops growing from one cycle to the next or passes pi (ours: we didn't find the length in the text)."""
    if len(u) % 2 == 0:
        raise ValueError("u needs an odd number of samples")
    if not 0.0 < phi0 < math.pi:
        raise ValueError("phi0 must lie between 0 and pi")
    h = duration_ms / (len(u) - 1)
    phi, parts = phi0, []
    for _ in range(MAX_CYCLES if cycles is None else cycles):
        out, end = _cycle(phi, u, h, prc.omega, prc.mean, prc.cos, prc.sin)
        if abs(end - 2.0 * math.pi) > CLOSES:
            raise ValueError(f"neuron 1 ends the cycle at {end:.6f} rad, not 2 pi: the stimulus isn't a solution")
        parts.append(out[1:] if parts else out)
        done = out[-1] <= phi or out[-1] >= math.pi
        phi = float(out[-1])
        if cycles is None and done:
            break
    trace = np.concatenate(parts)
    return PairRun(np.arange(len(trace)) * 2.0 * h, trace, len(parts))
