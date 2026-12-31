"""Constants of Ahmadi, Madadi Asl & Valizadeh (2026), arXiv 2608.15081v1 (CC BY 4.0).

mV, ms, pF, nS and pA throughout (nS x mV = pA; pA x ms / pF = mV). "Table 1" and section numbers are the paper's.
`Readings` holds what we couldn't find in the paper and had to choose (README.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DT_MS = 0.01  # Sec. 2.6
STEPS_PER_MS = round(1.0 / DT_MS)
TRANSIENT_MS, TOTAL_MS = 1500, 3000  # Secs. 2.5.1, 2.6

# Table 1
C_M = 250.0
V_TH = -50.0
V_RESET = -68.0
E_L = -70.0
G_L = 30.0
T_REF_MS = 1.7
DELTA_T = 2.0
E_EX, E_IN = 0.0, -80.0
TAU_EX, TAU_IN = 2.0, 6.5
DELAY_MS = 2.0
W_EE, W_EI, W_IE, W_II = 0.1, 0.1, 0.49, 0.49  # first letter = source; the table's minus sign marks inhibition
N_E, N_I = 800, 200
P_CONNECT = 0.1

I_DC, NOISE_SD = 700.0, 7.0  # Sec. 2.3

PULSE_MS = 2.0  # Sec. 2.4
PULSE_RANGE_PA = (50.0, 250.0)  # Sec. 3.4

V_PEAK = 0.0  # mV, the spike cut-off in NEST's documentation of this neuron model; we didn't find it in the paper


@dataclass(frozen=True)
class Readings:
    """What we chose for the network where we couldn't find it in the paper."""

    spike_at: Literal["peak", "threshold"] = "peak"  # the cut-off of the simulator model named in Sec. 2.6, or V_th (Sec. 2.1)
    noise_step_ms: float = 0.1  # how long each noise value is held
    start: Literal["leak", "uniform"] = "leak"  # every cell at E_L, or uniform between V_reset and V_th

    def __post_init__(self) -> None:
        held = self.noise_step_ms / DT_MS
        if (self.spike_at not in ("peak", "threshold") or self.start not in ("leak", "uniform")
                or held < 0.999 or abs(held - round(held)) > 1e-6):
            raise ValueError(f"unknown reading in {self}")

    @property
    def cutoff(self) -> float:
        return V_PEAK if self.spike_at == "peak" else V_TH
