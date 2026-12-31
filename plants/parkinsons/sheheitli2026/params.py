"""Constants of Sheheitli, Johnson, Wang, Aman & Vitek (2026), PLOS Comput Biol 22(10): e1014921 (CC BY 4.0).

Voltages in mV, times in ms, rates in Hz. Currents, recovery variables and conductances are in the Izhikevich model's
own units. "Table 1" and section names are the paper's. `Readings` holds what we couldn't find in the paper (README.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DT_MS = 0.05  # Table 1
STEPS_PER_S = round(1000.0 / DT_MS)
TRANSIENT_S, ANALYSIS_S = 3, 20  # Table 1: 23 s, the first 3 s dropped
REPLICATIONS = 12  # Table 1

V_PEAK = 30.0  # Table 1
P_CONNECT = 0.2  # Table 1, every projection
V_START = (-65.0, -50.0)  # Simulation protocol, uniform; u = b v

# Population heterogeneity
QUANTILES = (0.05, 0.95)
C_HALF_WIDTH, C_CLIP = 1.0, (-70.0, -48.0)
ETA_CENTER, ETA_HALF_WIDTH = 5.0, 2.0

N_STN, N_GPE = 5000, 2000


@dataclass(frozen=True)
class Cell:
    """Izhikevich constants of one population. The STN's reset potential is drawn, so `c` is only used for GPe."""

    a: float
    b: float
    d: float
    i_ext: float
    c: float = float("nan")


STN = Cell(0.008, 0.2, 2.0, 8.0)  # Table 1
LOOP_STN = Cell(0.002, 0.2, 0.6, 8.0)  # Table 1, STN-GPe loop model
GPE = Cell(0.005, 0.585, 4.0, 28.0, -65.0)  # Table 1, STN-GPe loop model
XI_HALF_WIDTH = 2.0  # GPe background current, Table 1

E_EXC, E_GABA = 0.0, -80.0  # Table 1
TAU_SYN = 1.5  # STN to STN, Table 1
TAU_AMPA, TAU_GABA = 2.0, 6.0  # loop, Table 1
W_GG = 0.10  # Table 1
LOOP_DELAY_MS, GPE_GPE_DELAY_MS = 6.0, 1.0  # Table 1


@dataclass(frozen=True)
class Readings:
    """Our choices where we couldn't find a detail of the integration in the paper."""

    decay: Literal["euler", "exact"] = "euler"  # synaptic conductances over one step

    def __post_init__(self) -> None:
        if self.decay not in ("euler", "exact"):
            raise ValueError(f"unknown reading in {self}")
