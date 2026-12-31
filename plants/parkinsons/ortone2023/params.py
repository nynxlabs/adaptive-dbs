"""Constants of Ortone et al. 2023 (PLOS Comput Biol 19(4): e1010645), with where each is printed.

Units: ms, mV, pF, nS, pA, kHz (events per ms). k is in nS/mV; a is in nS, for the FSN in nS/mV^2.
"""
from __future__ import annotations

from dataclasses import dataclass

DT_MS = 0.1  # section 1.9
WARMUP_MS, KEEP_MS = 500, 10_000  # section 1.9
REPEATS = 4  # section 1.7
SCALES = (1, 2, 4, 8)  # n, section 1.8

# Table 1. They add up to 13,872 cells.
SIZES = {"D1": 6000, "D2": 6000, "FSN": 420, "GPTA": 264, "GPTI": 780, "STN": 408}


@dataclass(frozen=True)
class Cell:
    """One column of Tables 2 and 3 (ext rows). `model`: 0 exponential, 1 quadratic, 2 quadratic with the FSN's own w."""

    model: int
    C: float
    E_L: float
    E_in: float
    tau_ex: float
    tau_in: float
    V_th: float
    I_e: float
    V_reset: float
    a: float
    b: float
    tau_w: float
    V_peak: float
    nu_ext: float  # Table 2, kHz
    w_ext: float  # Table 3, nS
    k: float = 0.0
    V_b: float = 0.0
    DT: float = 1.0
    g_L: float = 0.0
    E_ex: float = 0.0


T_REF_MS = 0.0  # Table 2, all cells
EXT_SPREAD = 0.05  # Table 2, dev-ext-weight, nS, all cells

CELLS = {
    "D1": Cell(1, 15.2, -78.2, -74.0, 12.0, 10.0, -29.7, 0.0, -60.0, -20.0, 67.0, 100.0, 40.0, 1.12, 0.45, k=1.0),
    "D2": Cell(1, 15.2, -80.0, -74.0, 12.0, 10.0, -29.7, 0.0, -60.0, -20.0, 91.0, 100.0, 40.0, 1.083, 0.45, k=1.0),
    "FSN": Cell(2, 80.0, -80.0, -74.0, 12.0, 10.0, -50.0, 0.0, -60.0, 0.025, 0.0, 5.0, 25.0, 0.944, 0.50, k=1.0, V_b=-55.0),
    "GPTI": Cell(0, 40.0, -55.1, -65.0, 10.0, 5.5, -54.7, 12.0, -60.0, 2.5, 70.0, 20.0, 15.0, 1.53, 0.25, DT=1.7, g_L=1.0),
    "GPTA": Cell(0, 60.0, -55.1, -65.0, 10.0, 5.5, -54.7, 1.0, -60.0, 2.5, 105.0, 20.0, 15.0, 0.17, 0.15, DT=2.55, g_L=1.0),
    "STN": Cell(0, 60.0, -80.2, -84.0, 4.0, 8.0, -64.0, 5.0, -70.0, 0.0, 0.05, 333.0, 15.0, 0.5, 0.25, DT=16.2, g_L=10.0),
}


@dataclass(frozen=True)
class Link:
    """One row of Table 3."""

    source: str
    target: str
    probability: float
    delay_ms: float
    weight: float  # nS
    excitatory: bool = False


LINKS = (
    Link("D1", "D1", 0.0607, 1.7, 0.12),
    Link("D1", "D2", 0.0140, 1.7, 0.30),
    Link("D2", "D1", 0.0653, 1.7, 0.36),
    Link("D2", "D2", 0.0840, 1.7, 0.20),
    Link("D2", "GPTI", 0.0833, 7.0, 1.28),
    Link("FSN", "D1", 0.0381, 1.7, 6.60),
    Link("FSN", "FSN", 0.0238, 1.0, 0.50),
    Link("FSN", "D2", 0.0262, 1.7, 4.80),
    Link("GPTI", "GPTI", 0.0321, 1.0, 1.20),
    Link("GPTI", "GPTA", 0.0321, 1.0, 0.35),
    Link("GPTI", "FSN", 0.0128, 7.0, 1.60),
    Link("GPTI", "STN", 0.0385, 1.0, 0.08),
    Link("GPTA", "D1", 0.0379, 7.0, 0.35),
    Link("GPTA", "D2", 0.0379, 7.0, 0.61),
    Link("GPTA", "FSN", 0.0379, 7.0, 1.85),
    Link("GPTA", "GPTA", 0.0189, 1.0, 0.35),
    Link("GPTA", "GPTI", 0.0189, 1.0, 1.20),
    Link("STN", "GPTA", 0.0735, 2.0, 0.13, True),
    Link("STN", "GPTI", 0.0735, 2.0, 0.42, True),
)

# S1 Text, Table A: what the two-loop version changes.
LOOP_FSN = {"nu_ext": 0.787, "I_e": -57.0}
LOOP_I_E = {"D2": -92.0, "GPTI-A": -160.0, "GPTI-B": -160.0, "D2*": -136.0, "GPTI*": -112.0, "STN*": -20.0}
LOOP_W_GP_FSN, LOOP_W_FSN_D2, LOOP_W_D2_GPTI = 0.85, 2.55, 0.68  # nS
HELPERS = {"D2*": "D2", "GPTI*": "GPTI", "STN*": "STN"}  # section 1.4

# Section 1.6, at D_d = 1.03
OPTO_DOPAMINE = 1.03
CORTEX_OFF_STN, MOTOR_FRACTION, CORTEX_OFF_MOTOR = 0.75, 0.2, 0.25
STN_KAPPA = (0.65, 1.7)
GPE_OFF_PA = {"GPTA": -480.0, "GPTI": -120.0}


@dataclass(frozen=True)
class Readings:
    """What we couldn't find in the paper. The defaults are our readings; none was chosen by its result.

    ext_spread: "half" draws a cell's outside weight from w +- 0.05 nS, "full" from w +- 0.025.
    initial: "rest" starts every cell at E_L; "spread" uniformly between V_reset and V_th.
    self_links: whether a cell may connect to itself.
    fsn_w: "printed" uses the FSN's cubic below V_b, as printed; "above" uses it above V_b (an option of ours).
    """

    ext_spread: str = "half"
    initial: str = "rest"
    self_links: bool = False
    fsn_w: str = "printed"

    def __post_init__(self):
        for value, allowed in ((self.ext_spread, ("half", "full")), (self.initial, ("rest", "spread")),
                               (self.fsn_w, ("printed", "above"))):
            if value not in allowed:
                raise ValueError(f"{value!r} is not one of {allowed}")
