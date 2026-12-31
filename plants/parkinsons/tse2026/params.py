"""Constants of Tse, Ermentrout & Rubin (2026), PLoS Comput Biol 22(8):e1013942 (CC BY 4.0).

Each comes from the table or section named beside it. Times are ms in the rate model and units of the
membrane time constant in the single-cell model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

POPS = ("STN", "Proto", "FSI", "D2")


@dataclass(frozen=True)
class Population:
    """One row of Table 1."""

    a: float        # gain (Hz)
    b: float        # sensitivity to input
    c: float        # offset of the sigmoid
    drive: float    # I_p, in the units of g * rate
    tau_ms: float


TABLE1 = {
    "STN": Population(31.3, 0.127, 2.33, 0.0, 12.0),
    "Proto": Population(108.0, 0.0198, 2.33, -30.0, 10.0),
    "FSI": Population(41.6, 0.0327, 5.28, -20.0, 20.0),
    "D2": Population(6.61, 0.0326, 5.28, -80.0, 20.0),
}
TARGET_HZ = {"STN": (12.0, 20.0), "Proto": (40.0, 60.0), "FSI": (10.0, 20.0), "D2": (0.5, 2.5)}  # Table 1's target ranges
# (target, source): strength, Table 2; every other connection is zero
TABLE2 = {("STN", "Proto"): -0.4, ("Proto", "D2"): -50.0, ("Proto", "STN"): 4.0, ("FSI", "Proto"): -4.0, ("D2", "FSI"): -10.0}


@dataclass(frozen=True)
class RateParams:
    """Eq. 1 with Tables 1 and 2. `delay_ms` is the Proto to STN delay, the only one the paper varies.
    `g_proto_stn` and `drive_proto` replace the value in `weights` and `populations`; None keeps it."""

    delay_ms: float = 0.0
    g_proto_stn: float | None = None
    drive_proto: float | None = None
    stn_on_ms: float = 0.0          # the STN to Proto connection is off before this time (975 ms in Fig. 3)
    populations: dict[str, Population] = field(default_factory=lambda: dict(TABLE1))
    weights: dict[tuple[str, str], float] = field(default_factory=lambda: dict(TABLE2))


@dataclass(frozen=True)
class Cell:
    """A dimensionless integrate-and-fire cell under periodic inhibition (Eq. 2-4)."""

    model: str              # "LIF", "QIF" or "EIF"
    current: float          # I
    a: float                # inhibition amplitude
    period: float           # T
    v_reset: float
    v_th: float = 1.0
    slope: float = 0.0      # Delta_T, EIF only
    v_t: float = 0.0        # EIF only


# Fig. 6 to 8 (Methods, single neuron models)
EXAMPLES = {
    "LIF": Cell("LIF", 1.25, 0.15, 2.0, -0.2),
    "QIF": Cell("QIF", 0.62, 0.41, 2.0, -0.2),
    "EIF": Cell("EIF", 0.14, 0.21, 2.0, -0.2, slope=0.14, v_t=0.0),
}


@dataclass(frozen=True)
class Sweep:
    """A row of Table 3: the fixed values (in `cell`, whose I and a are placeholders) and ranges."""

    cell: Cell
    current: tuple[float, float]
    a: tuple[float, float]


TABLE3 = {
    "LIF": Sweep(Cell("LIF", 0.0, 0.0, 10.0, 0.0), (1.005, 1.08), (0.1, 1.0)),
    "QIF": Sweep(Cell("QIF", 0.0, 0.0, 50.0, 0.0), (0.003, 0.012), (0.005, 0.02)),
    "EIF": Sweep(Cell("EIF", 0.0, 0.0, 8.0, 0.1, slope=0.17, v_t=0.2), (0.06, 0.11), (0.02, 0.1)),
}
