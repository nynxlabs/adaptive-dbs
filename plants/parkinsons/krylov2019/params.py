"""Parameters of the two ensembles of Krylov, Dylov & Rosenblum (arXiv 1909.12154v2).

Comments say where in the paper each number is. Everything is dimensionless. Pulse times are whole
numbers of integration steps (delta), as the paper gives them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class EnsembleParams:
    """One population: `kind` picks the equations, the rest are its constants."""

    kind: Literal["bvdp", "hr"]
    n: int              # N, number of units
    eps: float          # coupling strength epsilon
    i_mean: float       # mean of the Gaussian currents I_k
    i_sd: float         # their standard deviation
    dt: float           # integration step delta (model time units)


# Eq. 1 and the text below it; N and eps from III.B; delta from III.A
BVDP = EnsembleParams(kind="bvdp", n=1000, eps=0.03, i_mean=0.6, i_sd=0.1, dt=0.2)
# Eq. 2 and the text below it; N and eps from III.B; delta from III.A
HR = EnsembleParams(kind="hr", n=5000, eps=0.2, i_mean=3.0, i_sd=0.02, dt=0.1)


@dataclass(frozen=True)
class PulseShape:
    """A pulse of height A for `tau1` steps, then, if `tau2` is set, -A tau1/tau2 for `tau2` steps
    (II.C). A new pulse starts every `interval` steps (Delta)."""

    tau1: int
    interval: int
    tau2: int | None = None

    def __post_init__(self) -> None:
        if min(self.tau1, self.interval) < 1 or (self.tau2 is not None and self.tau2 < 1):
            raise ValueError("pulse times are whole numbers of steps, at least 1")

    def wave(self) -> list[float]:
        """The pulse of unit height, one value per integration step."""
        return [1.0] * self.tau1 + ([-self.tau1 / self.tau2] * self.tau2 if self.tau2 else [])


BVDP_RECT = PulseShape(tau1=1, interval=5)              # Fig. 4 caption
BVDP_BALANCED = PulseShape(tau1=1, tau2=2, interval=2)  # Fig. 5 caption
HR_RECT = PulseShape(tau1=1, interval=5)                # Fig. 6 caption
HR_BALANCED = PulseShape(tau1=1, tau2=5, interval=8)    # III.B
