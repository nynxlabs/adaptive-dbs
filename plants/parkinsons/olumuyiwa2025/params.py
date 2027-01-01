"""Constants of Olumuyiwa & Kumar (2025), ACC 2025, read from the NIH author manuscript (PMC13179481).

Voltages and synaptic strengths in mV, times in ms, rates in Hz. Sections and equations are the manuscript's.
`Readings` and `Stimulation` hold the settings we had to choose, or leave to you; README.md lists them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

N_E, N_I = 400, 100  # III.A
DT_MS = 0.1  # III.F, Euler

# Table I
V_RESET, V_THRES = 14.0, 20.0
MU_E, MU_I = 20.5, 18.8
SIGMA_E, SIGMA_I = 0.3, 1.0
TAU_M, TAU_D, TAU_R, T_DELAY = 10.0, 1.0, 1.0, 5.0
J_IE, J_II, J_EE = 300.0, 50.0, 50.0  # J_ab: from a to b
A_LTP, A_LTD = 1.0, -1.1
TAU_LTP, TAU_LTD = 20.0, 22.0
A_0, ETA = 0.005, 1.0

# III.A
P_EE, P_EI, P_IE, P_II = 0.01, 0.1, 0.3, 0.1
C_CROSS = 0.3 * (N_E + N_I)  # C_EI = C_IE
C_SAME = float(N_E + N_I)  # C_EE = C_II

W_INIT = (0.001, 1.0)  # III.F, uniform
W_EI0 = 1.0  # Table I
WEIGHT_BOUNDS_MV = (10.0, 250.0)  # IV.B, bounds of J_EI W_EI

# III.C
D_E, D_I = 2.0, 4.0  # Eq. 11
PULSE_WIDTH_MS = 2.0
ON_S, OFF_S = 5.0, 1.0
RATE_WINDOW_MS = 50.0  # III.D
BIN_MS = 2.5  # III.E


@dataclass(frozen=True)
class Readings:
    """Our choices for the network itself. The defaults are the ones our Fig. 4 score uses; Fig. 3 takes `uniform` weights."""

    noise: Literal["white", "per_step"] = "white"  # per_step: one N(0, 1) number per step, scaled by dt
    w_ei_start: Literal["table", "uniform"] = "table"  # all at 1, or uniform like the other weights
    trace_jump: Literal["a0", "a0_over_tau"] = "a0"  # what a spike adds to a learning trace

    def __post_init__(self) -> None:
        if (self.noise not in ("white", "per_step") or self.w_ei_start not in ("table", "uniform")
                or self.trace_jump not in ("a0", "a0_over_tau")):
            raise ValueError(f"unknown setting in {self}")


@dataclass(frozen=True)
class Stimulation:
    """How a pulse reaches the grid (III.C, Eq. 11). Nothing has a default: you choose all three."""

    spacing: float  # distance between neighbouring neurons, in the units of 1/d. We didn't find it
    centre: Literal["formula", "middle"]  # sqrt(0.5 N) + 1 on both axes, or the neuron in the middle, sqrt(N)/2 + 1
    width_is: Literal["phase", "pulse"]  # what lasts 2 ms: each phase, or both together

    def __post_init__(self) -> None:
        if self.spacing <= 0 or self.centre not in ("formula", "middle") or self.width_is not in ("phase", "pulse"):
            raise ValueError(f"unknown setting in {self}")
