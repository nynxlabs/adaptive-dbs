"""Every constant of the network, from Lindahl & Hellgren Kotaleski (2016), eNeuro 3(6):
ENEURO.0156-16.2016 (CC BY 4.0), Tables 1-9 and Methods. What we chose ourselves is listed in the README.

Units: ms, mV, pF, nS, pA (nS x mV = pA, pF x mV / ms = pA), input rates in Hz.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

POPS = ("D1", "D2", "FSN", "TA", "TI", "SNr", "STN")     # order of the cells in every flat array
SIZES = {"D1": 37971, "D2": 37971, "FSN": 1599, "TA": 329, "TI": 988, "SNr": 754, "STN": 388}   # Table 1
TI_TO_FSN = 0.10            # share of TI cells that project to the striatum
MSN_REACH, FSN_REACH = 2800, 540    # MSNs an MSN / an FSN can contact, both types together
SD_C, SD_VT = 0.10, 1.0     # spread of C (share of the mean) and of the threshold (mV)


@dataclass(frozen=True)
class Cell:
    """One of Tables 2-6."""

    model: str              # "quad": Eq. 1; "fsn": Eq. 1 with the cubic recovery; "adex": Eq. 2; "stn": Eq. 2 + s3I
    C: float
    v_rest: float           # v_r or E_L
    v_t: float              # v_th or V_T
    v_reset: float          # c or V_r
    v_peak: float           # v_peak or t^f
    a: float                # quad, fsn: rate, 1/ms; adex: nS
    b: float                # quad, fsn: voltage dependence of u; adex: spike-triggered jump, pA
    d: float = 0.0          # quad, fsn: spike-triggered jump, pA
    k: float = 0.0
    v_b: float = 0.0        # fsn
    g_L: float = 0.0        # adex
    delta_T: float = 1.0    # adex
    tau_w: float = 1.0      # adex
    I_e: float = 0.0        # adex


CELLS = {
    "D1": Cell("quad", 15.2, -78.2, -29.7, -60.0, 40.0, 0.01, -20.0, d=66.9, k=1.0),                  # Table 4
    "D2": Cell("quad", 15.2, -80.0, -29.7, -60.0, 40.0, 0.01, -20.0, d=91.0, k=1.0),                  # Table 4
    "FSN": Cell("fsn", 80.0, -64.4, -50.0, -60.0, 25.0, 0.2, 0.025, d=0.0, k=1.0, v_b=-55.0),         # Table 2
    "TA": Cell("adex", 60.0, -55.1, -54.7, -60.0, 15.0, 2.5, 105.0, g_L=1.0, delta_T=2.55, tau_w=20.0, I_e=1.0),   # Table 3
    "TI": Cell("adex", 40.0, -55.1, -54.7, -60.0, 15.0, 2.5, 70.0, g_L=1.0, delta_T=1.7, tau_w=20.0, I_e=12.0),    # Table 3
    "SNr": Cell("adex", 80.0, -55.8, -55.2, -65.0, 20.0, 3.0, 200.0, g_L=3.0, delta_T=1.8, tau_w=20.0, I_e=15.0),  # Table 5
    "STN": Cell("stn", 60.0, -80.2, -64.0, -70.0, 15.0, 0.3, 0.05, g_L=10.0, delta_T=16.2, tau_w=333.0, I_e=5.0),  # Table 6
}
STN_A_BELOW = -70.0         # the STN's a acts below this potential only (Table 6)


@dataclass(frozen=True)
class Projection:
    """One connection: Table 1 (fan-in), Table 7 (conductance) and Table 8 (short-term plasticity)."""

    pre: str
    post: str
    fan_in: int
    g: float                # nS
    tau: float              # ms
    delay: float            # ms
    e_rev: float            # mV
    stp: tuple[float, float, float] | None = None       # U, tau_rec, tau_fac

    @property
    def name(self) -> str:
        return f"{self.pre}-{self.post}"


_FSN_STP = (0.29, 902.0, 53.0)
PROJECTIONS = (
    Projection("D1", "D1", 364, 0.15, 8.0, 1.7, -74.0),
    Projection("D1", "D2", 84, 0.375, 8.0, 1.7, -74.0),
    Projection("D2", "D1", 392, 0.45, 8.0, 1.7, -74.0),
    Projection("D2", "D2", 504, 0.35, 8.0, 1.7, -74.0),
    Projection("FSN", "D1", 16, 6.0, 11.0, 1.7, -74.0, _FSN_STP),
    Projection("FSN", "D2", 11, 6.0, 11.0, 1.7, -74.0, _FSN_STP),
    Projection("TA", "D1", 10, 0.04, 87.0, 7.0, -74.0),
    Projection("TA", "D2", 10, 0.08, 76.0, 7.0, -74.0),
    Projection("FSN", "FSN", 10, 1.0, 6.0, 1.7, -74.0, _FSN_STP),
    Projection("TA", "FSN", 10, 0.51, 66.0, 7.0, -74.0, _FSN_STP),
    Projection("TI", "FSN", 10, 2.0, 17.0, 7.0, -74.0, _FSN_STP),
    Projection("TI", "SNr", 32, 76.0, 2.1, 3.0, -72.0, (0.196, 969.0, 0.0)),
    Projection("D1", "SNr", 500, 2.0, 5.2, 7.0, -80.0, (0.0192, 623.0, 559.0)),
    Projection("STN", "SNr", 30, 0.91, 12.0, 4.5, 0.0, (0.35, 800.0, 0.0)),
    Projection("D2", "TI", 500, 2.0, 6.0, 7.0, -65.0, (0.24, 11.0, 73.0)),
    Projection("STN", "TA", 30, 0.11, 12.0, 2.0, 0.0),
    Projection("STN", "TI", 30, 0.35, 12.0, 2.0, 0.0),
    Projection("TA", "TA", 5, 0.33, 5.0, 1.0, -65.0),
    Projection("TA", "TI", 5, 1.3, 5.0, 1.0, -65.0),
    Projection("TI", "TA", 25, 0.33, 5.0, 1.0, -65.0),
    Projection("TI", "TI", 25, 1.3, 5.0, 1.0, -65.0),
    Projection("TI", "STN", 30, 0.08, 8.0, 1.0, -84.0),
)
# Fig. 9B only: MSN D2 to TA "with conductance similar to that of MSN-TI synapses"
D2_TA = Projection("D2", "TA", 0, 2.0, 6.0, 7.0, -65.0, (0.24, 11.0, 73.0))
NAMES = tuple(p.name for p in PROJECTIONS) + (D2_TA.name,)


@dataclass(frozen=True)
class External:
    """Poisson input of one population: Table 1 (rate, modulation) and Table 7."""

    rate: dict              # Hz per cell, by cortical state
    mod: dict               # share of the rate that the square wave adds and removes
    delay: float
    g_ampa: float
    tau_ampa: float
    g_nmda: float = 0.0
    tau_nmda: float = 160.0


def _ext(slow, act, a_slow, a_act, *rest, **kw):
    return External({"slow": slow, "activation": act}, {"slow": a_slow, "activation": a_act}, *rest, **kw)


EXTERNAL = {
    "D1": _ext(448, 546, 0.11, 0.11, 2.5, 0.5, 12.0, g_nmda=0.11),
    "D2": _ext(592, 722, 0.11, 0.11, 2.5, 0.5, 12.0, g_nmda=0.019),
    "FSN": _ext(646, 787, 0.11, 0.11, 2.5, 0.5, 12.0),
    "TA": _ext(100, 200, 0.0, 0.0, 5.0, 0.5, 5.0),
    "TI": _ext(720, 1530, 0.0, 0.0, 5.0, 0.5, 5.0),
    "SNr": _ext(1800, 1800, 0.0, 0.0, 5.0, 0.5, 5.0),
    "STN": _ext(170, 250, 0.11, 0.35, 2.5, 0.25, 4.0, g_nmda=0.00625),
}
MOD_HZ = {"slow": 1.0, "activation": 20.0}

DOP_NORMAL, DOP_LESION = 0.8, 0.0               # alpha_dop
BETA_CTX_STN_STRONG = -1.5 / 1.3                # an option: the input is 2.5 times as strong at no dopamine as at full dopamine

# What dopamine changes: p becomes p (1 + beta (alpha_dop - 0.8)). Table 9 and Tables 2-5.
# name -> (what, where, beta); `what` is g, fan_in, ampa, nmda, v_rest or d.
DOPAMINE = {
    "E_L.GPe": ("v_rest", ("TA", "TI"), -0.181),
    "E_L.SNr": ("v_rest", ("SNr",), -0.0896),
    "v_r.FSN": ("v_rest", ("FSN",), -0.078),
    "v_r.D1": ("v_rest", ("D1",), 0.0296),
    "d.D1": ("d", ("D1",), -0.450),
    "FSN-FSN": ("g", ("FSN-FSN",), -1.27),
    "GPe-FSN": ("g", ("TA-FSN", "TI-FSN"), -0.53),
    "GPe-GPe": ("g", ("TA-TA", "TA-TI", "TI-TA", "TI-TI"), -0.83),
    "D2-TI": ("g", ("D2-TI", "D2-TA"), -0.83),
    "STN-GPe": ("g", ("STN-TA", "STN-TI"), -0.45),
    "CTX-D1": ("nmda", ("D1",), 1.04),
    "CTX-D2": ("ampa", ("D2",), -0.26),
    "N.FSN-D2": ("fan_in", ("FSN-D2",), -0.90),
    "MSN-MSN": ("g", ("D1-D1", "D1-D2", "D2-D1", "D2-D2"), 0.88),
    "N.MSN-MSN": ("fan_in", ("D1-D1", "D1-D2", "D2-D1", "D2-D2"), 0.88),
    "TA-D1": ("g", ("TA-D1",), -1.22),
    "TA-D2": ("g", ("TA-D2",), -1.15),
    "D1-SNr": ("g", ("D1-SNr",), 0.56),
    "CTX-STN": ("both", ("STN",), -0.45),       # ampa and nmda
    "TI-STN": ("g", ("TI-STN",), -0.24),
}


@dataclass(frozen=True)
class NetworkParams:
    """One condition. The defaults are the paper's control network in the activated cortical state."""

    dop: float = DOP_NORMAL
    state: str = "activation"
    modulated: bool = True              # the 20 Hz (activation) or 1 Hz (slow) square wave
    restore: tuple[str, ...] = ()       # names of `DOPAMINE` kept at their control value (Fig. 4B, 8A)
    scale: float = 1.0                  # share of the 80,000 cells; fan-ins stay
    g_scale: Mapping[str, float] = field(default_factory=dict)      # factor on a projection (Table 10); 0 removes it
    fan_in: Mapping[str, int] = field(default_factory=dict)         # replaces a fan-in (Fig. 9B, 9F)
    tau: Mapping[str, float] = field(default_factory=dict)          # replaces a decay time (Fig. 9A)
    ext_delay: Mapping[str, float] = field(default_factory=dict)    # replaces a cortical delay (Fig. 9C, 9D)
    ext_factor: Mapping[str, float] = field(default_factory=dict)   # factor on an external rate (Fig. 5A)
    silent: tuple[str, ...] = ()        # populations that never spike (Table 11, "Silent")
    channels: str = ""                  # "", "D1" or "D1+D2": which pathways carry two action channels (Fig. 6A)
    beta_ctx_stn: float = -0.45         # or BETA_CTX_STN_STRONG
    mg_mM: float = 1.0                  # magnesium in Eq. 4: our choice
    stn_reset_rule: bool = True         # a spike at w < 0 resets to V_r + max(w - 15, 20); False: to V_r
    fsn_recovery: str = "above"         # the side of v_b on which the cubic term acts: "above" (our change) or "below"

    def __post_init__(self):
        if self.state not in MOD_HZ:
            raise ValueError(f"state must be one of {tuple(MOD_HZ)}")
        if self.fsn_recovery not in ("above", "below"):
            raise ValueError("fsn_recovery must be 'above' or 'below'")
        if self.channels not in ("", "D1", "D1+D2"):
            raise ValueError("channels must be '', 'D1' or 'D1+D2'")
        for what, known in (("restore", DOPAMINE), ("g_scale", NAMES), ("fan_in", NAMES), ("tau", NAMES),
                            ("ext_delay", EXTERNAL), ("ext_factor", EXTERNAL), ("silent", POPS)):
            bad = set(getattr(self, what)) - set(known)
            if bad:
                raise ValueError(f"unknown name in {what}: {sorted(bad)}")

    def sizes(self) -> dict[str, int]:
        return {p: max(2, round(n * self.scale)) for p, n in SIZES.items()}

    def dopamine_factor(self, what: str, where: str) -> float:
        """The factor dopamine puts on parameter `what` of `where`; 1 at the normal level."""
        f = 1.0
        for name, (kind, places, beta) in DOPAMINE.items():
            if where in places and (kind == what or (kind == "both" and what in ("ampa", "nmda"))) and name not in self.restore:
                beta = self.beta_ctx_stn if name == "CTX-STN" else beta
                f *= 1.0 + beta * (self.dop - DOP_NORMAL)
        return f

    def cell(self, pop: str) -> dict:
        c = CELLS[pop]
        return {"v_rest": c.v_rest * self.dopamine_factor("v_rest", pop), "d": c.d * self.dopamine_factor("d", pop)}

    def projections(self) -> list[Projection]:
        """The projections of this condition, with dopamine and the perturbations applied; absent ones left out."""
        out = []
        for p in (*PROJECTIONS, D2_TA):
            n = round(self.fan_in.get(p.name, p.fan_in) * self.dopamine_factor("fan_in", p.name))
            g = p.g * self.dopamine_factor("g", p.name) * self.g_scale.get(p.name, 1.0)
            if n > 0 and g > 0:
                out.append(Projection(p.pre, p.post, n, g, self.tau.get(p.name, p.tau), p.delay, p.e_rev, p.stp))
        return out


@dataclass(frozen=True)
class Numerics:
    dt_ms: float = 0.1          # every delay in Table 7 is a whole number of these
    bin_ms: float = 1.0         # the plant's shortest step

    @property
    def steps_per_bin(self) -> int:
        n = round(self.bin_ms / self.dt_ms)
        if abs(n * self.dt_ms - self.bin_ms) > 1e-9:
            raise ValueError("bin_ms must be a whole number of dt_ms")
        return n


@dataclass(frozen=True)
class PlantConfig:
    network: NetworkParams = field(default_factory=lambda: NetworkParams(dop=DOP_LESION))
    numerics: Numerics = field(default_factory=Numerics)
    target: str = "STN"         # the nucleus the current goes into
