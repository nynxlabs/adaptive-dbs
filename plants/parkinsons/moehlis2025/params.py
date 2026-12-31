"""Constants of Moehlis, Zimet & Rajabi (2025), arXiv 2509.19531v1, each with its place in the paper."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Neuron:
    """Reduced Hodgkin-Huxley neuron. mV, ms, mS/cm2, uA/cm2, uF/cm2."""

    VNa: float = 50.0    # Appendix
    VK: float = -77.0
    VL: float = -54.4
    gNa: float = 120.0
    gK: float = 36.0
    gL: float = 0.3
    C: float = 1.0
    Ib: float = 10.0     # §III


@dataclass(frozen=True)
class Population:
    """§IV. The settings below the line are ours: we didn't find them in the paper."""

    n: int = 100
    alpha: float = 0.04         # coupling, 1/ms (C = 1)
    D: float = 2.0              # noise
    # ---- ours, see the README
    dt_ms: float = 0.01         # Euler-Maruyama step
    noise: str = "white"        # "white" = sqrt(2 D dt) N(0,1) per step; "per_step" = sqrt(2 D) N(0,1) dt
    start_phase: float = 0.0    # every neuron at this phase (rad) of the uncoupled cycle


PERIOD_MS = 11.85               # §III, printed; the model's own period is computed in neuron.py
HARMONICS = 200                 # §III
SPIKE_MV = 0.0                  # ours: a spike is an upward crossing of 0 mV
