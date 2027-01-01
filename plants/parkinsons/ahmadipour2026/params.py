"""Every constant of the network, from Ahmadipour, Fattorini, Meneghetti & Mazzoni (2026), PLOS
Comput Biol 22:e1013280 (CC BY 4.0), tables 1-5 and Methods. Choices marked "ours" are for what we didn't find in the
paper; the README lists them.

Units: ms, mV, pF, nS, pA (so nS x mV = pA and pF x mV / ms = pA), rates in kHz.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

POPS = ("D1", "D2", "FSN", "GPe-TA", "GPe-TI", "STN")     # order of the cells in every flat array
SIZES = {"D1": 6000, "D2": 6000, "FSN": 420, "GPe-TA": 264, "GPe-TI": 780, "STN": 408}   # Table 1


@dataclass(frozen=True)
class Cell:
    """One column of Table 2."""

    model: str              # "adex": Eq. 1; "quad": Eq. 2; "fsn": Eq. 3
    C: float
    E_L: float
    E_in: float
    tau_ex: float
    tau_in: float
    V_th: float
    I_e: float
    V_reset: float
    a: float                # nS; nS/mV2 for the FSN
    b: float
    tau_w: float
    V_peak: float
    rate_ext: float         # kHz, the reference rate of the external Poisson input
    w_ext: float            # nS, Table 3, rows "ext"
    delta_T: float = 1.0    # adex only
    g_L: float = 0.0        # adex only
    k: float = 0.0          # quad and fsn only
    V_b: float = 0.0        # fsn only
    E_ex: float = 0.0
    tau_rec: float = 7.0    # GPe-TI only: its recurrent inhibition (Table 2, dagger)


CELLS = {
    "D1": Cell("quad", 15.2, -78.2, -74.0, 12.0, 10.0, -29.7, 0.0, -60.0, -20.0, 67.0, 100.0, 40.0, 1.12, 0.45, k=1.0),
    "D2": Cell("quad", 15.2, -80.0, -74.0, 12.0, 10.0, -29.7, 0.0, -60.0, -20.0, 91.0, 100.0, 40.0, 1.08, 0.45, k=1.0),
    "FSN": Cell("fsn", 80.0, -80.0, -74.0, 12.0, 10.0, -50.0, 0.0, -60.0, 0.025, 0.0, 5.0, 25.0, 0.94, 0.50, k=1.0,
                V_b=-55.0),
    "GPe-TA": Cell("adex", 60.0, -55.1, -65.0, 10.0, 5.5, -54.7, 1.0, -60.0, 2.5, 105.0, 20.0, 15.0, 0.10, 0.15,
                   delta_T=2.55, g_L=1.0),
    "GPe-TI": Cell("adex", 40.0, -55.1, -65.0, 10.0, 5.5, -54.7, 12.0, -60.0, 2.5, 70.0, 20.0, 15.0, 0.82, 0.25,
                   delta_T=1.7, g_L=1.0),
    "STN": Cell("adex", 60.0, -80.2, -84.0, 4.0, 8.0, -64.0, 5.0, -70.0, 0.0, 0.05, 333.0, 15.0, 0.50, 0.25,
                delta_T=16.2, g_L=10.0),
}


@dataclass(frozen=True)
class Projection:
    """One row of Table 3."""

    pre: str
    post: str
    p: float
    delay: float            # ms
    w: float                # nS

    @property
    def kind(self) -> str:
        """Which conductance it feeds: "ex", "in", or "rec" (GPe-TI onto itself, Table 2 dagger)."""
        if self.pre == "STN":
            return "ex"
        return "rec" if self.pre == self.post == "GPe-TI" else "in"


PROJECTIONS = (
    Projection("D1", "D1", 0.0607, 1.7, 0.12),
    Projection("D1", "D2", 0.0140, 1.7, 0.30),
    Projection("D2", "D1", 0.0653, 1.7, 0.36),
    Projection("D2", "D2", 0.0840, 1.7, 0.20),
    Projection("D2", "GPe-TI", 0.0833, 7.0, 1.28),
    Projection("FSN", "D1", 0.0381, 1.7, 6.60),
    Projection("FSN", "FSN", 0.0238, 1.0, 0.50),
    Projection("FSN", "D2", 0.0262, 1.7, 4.80),
    Projection("GPe-TI", "GPe-TI", 0.0321, 1.8, 1.10),
    Projection("GPe-TI", "GPe-TA", 0.0321, 1.8, 0.35),
    Projection("GPe-TI", "FSN", 0.0128, 7.0, 1.60),
    Projection("GPe-TI", "STN", 0.0385, 1.8, 0.08),
    Projection("GPe-TA", "D1", 0.0379, 7.0, 0.35),
    Projection("GPe-TA", "D2", 0.0379, 7.0, 0.61),
    Projection("GPe-TA", "FSN", 0.0379, 7.0, 1.85),
    Projection("GPe-TA", "GPe-TA", 0.0189, 1.8, 0.35),
    Projection("GPe-TA", "GPe-TI", 0.0189, 1.8, 1.20),
    Projection("STN", "GPe-TA", 0.0735, 2.0, 0.13),
    Projection("STN", "GPe-TI", 0.0735, 2.0, 0.42),
)


@dataclass(frozen=True)
class Plasticity:
    """One row of Table 4."""

    tau_F: float
    tau_D: float
    inc_F: float
    inc_D: float
    F_bound: float


STP_TYPES = ("facilitation", "depression", "pseudo-linear")
STP = {
    "facilitation": Plasticity(241.0, 491.0, 1.40, 0.90, 5.0),
    "depression": Plasticity(148.0, 764.0, 1.64, 0.55, 5.0),
    "pseudo-linear": Plasticity(345.0, 700.0, 1.34, 0.86, 5.0),
}

DD_HEALTHY, DD_PD = 0.166, 0.5      # Methods, "Modeling of dopamine depletion"
DD_ALTERED, PHI_ALTERED = 0.3, -0.4  # the combination used with synaptic alterations (S6 Fig)


def d2_rate_factor(dd: float) -> float:
    """Eq. 8: the external rate onto D2 cells over its reference value."""
    return 0.3 * dd + 0.75


# Table 5: (pre, post) -> beta; a parameter becomes p (1 + beta phi).
_MSN, _GPE = ("D1", "D2"), ("GPe-TA", "GPe-TI")
BETA_WEIGHT = {
    ("FSN", "FSN"): -1.27, ("GPe-TA", "FSN"): -0.53, ("D2", "GPe-TI"): -0.83,
    ("GPe-TA", "D1"): -1.22, ("GPe-TA", "D2"): -1.15, ("GPe-TI", "STN"): -0.24,
    **{(a, b): -0.83 for a in _GPE for b in _GPE},
    **{("STN", b): -0.45 for b in _GPE},
    **{(a, b): 0.88 for a in _MSN for b in _MSN},
}
BETA_PROB = {("FSN", "D2"): -0.90, **{(a, b): 0.88 for a in _MSN for b in _MSN}}


@dataclass(frozen=True)
class NetworkParams:
    """The network and its condition. The defaults are the parkinsonian network with plasticity."""

    dd: float = DD_PD                          # dopamine depletion, Eq. 8
    phi: float = 0.0                           # synaptic alterations, Table 5; 0 = none
    stp_onto: tuple[str, ...] = _GPE           # targets whose STN synapses are plastic (S5 Fig)
    stp_types: tuple[str, ...] = STP_TYPES     # the types drawn from, with equal chance (S3 Fig)
    tau_F_scale: float = 1.0                   # S2 Fig
    tau_D_scale: float = 1.0
    scale: float = 1.0                         # cells per population; for cost and wiring checks only

    def __post_init__(self):
        # panel files hand over lists
        object.__setattr__(self, "stp_onto", tuple(self.stp_onto))
        object.__setattr__(self, "stp_types", tuple(self.stp_types))
        if set(self.stp_onto) - set(_GPE) or set(self.stp_types) - set(STP_TYPES) or not self.stp_types:
            raise ValueError(f"unknown plasticity target or type: {self.stp_onto}, {self.stp_types}")
        if not 0 < self.scale <= 1:
            raise ValueError("scale is a fraction of the paper's network")

    def sizes(self) -> dict[str, int]:
        return {p: max(4, round(n * self.scale)) for p, n in SIZES.items()}

    def projections(self) -> tuple[Projection, ...]:
        """Table 3 with the alterations of Table 5. A scaled-down network divides the weights by
        `scale`, which keeps each cell's mean input (not its fluctuations)."""
        out = []
        for q in PROJECTIONS:
            key = (q.pre, q.post)
            p = q.p * (1 + BETA_PROB.get(key, 0.0) * self.phi)
            w = q.w * (1 + BETA_WEIGHT.get(key, 0.0) * self.phi) / self.scale
            if not 0 <= p <= 1 or w < 0:
                raise ValueError(f"phi = {self.phi} gives {key} probability {p} and weight {w}")
            out.append(Projection(q.pre, q.post, p, q.delay, w))
        return tuple(out)

    def rate_ext(self, pop: str) -> float:
        return CELLS[pop].rate_ext * (d2_rate_factor(self.dd) if pop == "D2" else 1.0)


@dataclass(frozen=True)
class Numerics:
    dt_ms: float = 0.04                        # fourth-order Runge-Kutta
    bin_ms: float = 1.0                        # the paper's activity bins
    # ours: V starts uniform between these, everything else at rest
    v0_mV: tuple[float, float] = (-70.0, -60.0)
    # does a spike's conductance use F and D from before or after its own jump? ("before" is ours)
    stp_order: str = "before"

    def __post_init__(self):
        if self.stp_order not in ("before", "after"):
            raise ValueError("stp_order is 'before' or 'after'")
        n = self.bin_ms / self.dt_ms
        if not math.isclose(n, round(n), rel_tol=1e-9):
            raise ValueError("a bin must be a whole number of steps")

    @property
    def steps_per_bin(self) -> int:
        return round(self.bin_ms / self.dt_ms)

    def delay_steps(self, delay_ms: float) -> int:
        """Nearest step, halves up (ours): 1.7 ms becomes 43 steps of 0.04 ms, 1.72 ms."""
        return math.floor(round(delay_ms / self.dt_ms, 6) + 0.5)


@dataclass(frozen=True)
class PlantConfig:
    network: NetworkParams = field(default_factory=NetworkParams)
    numerics: Numerics = field(default_factory=Numerics)
    # "periodic", or "poisson" (one random train shared by every stimulated axon, ours)
    # or "poisson-independent" (each axon its own)
    pattern: str = "periodic"

    def __post_init__(self):
        if self.pattern not in ("periodic", "poisson", "poisson-independent"):
            raise ValueError(f"unknown pulse pattern {self.pattern!r}")
