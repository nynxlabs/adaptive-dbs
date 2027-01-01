"""Leblois, Boraud, Meissner, Bergman & Hansel 2006 (J Neurosci 26:3567-3583): constants with their sources.

Times in ms. Activities, thresholds, noise and inputs in the paper's model units; `RATE_PER_UNIT` turns activity into spikes/s.
Projections are named target_source, as in the paper's G_{target source}.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

POPULATIONS = ("ctx", "str", "stn", "gpi", "th")
PROJECTIONS = ("ctx_th", "str_ctx", "stn_ctx", "gpi_stn", "gpi_str", "th_gpi")

DT = 0.5  # Integration method
TAU = 5.0  # Fig. 4 caption; we use it for the detailed model too
MU = 4.0  # tau_STNCtx / tau: 20 ms / 5 ms, Fig. 4 caption
GAMMA = 0.4  # Table 1
DELAYS = {"str_ctx": 6.0, "gpi_str": 10.0, "th_gpi": 5.0, "ctx_th": 5.0, "stn_ctx": 5.0, "gpi_stn": 5.0}  # Table 1
N_SIM = 1000  # Numerical simulations of the detailed model
K_SIM = {"str_ctx": 909, "stn_ctx": 92, "gpi_stn": 446, "th_gpi": 333, "ctx_th": 500, "gpi_str": 48}  # same section
K_GPI_STR_CHECK = 333  # the paper's K = 500 check, put through its Eq. 12 with a large source population

# Table 1.
REDUCED_G = {"gpi_str": 12.0, "th_gpi": 0.3, "ctx_th": 0.97, "stn_ctx": 2.0, "gpi_stn": 3.4}
REDUCED_T = {"ctx": 0.1, "str": 0.0, "gpi": 0.1, "stn": -0.1, "th": -0.25}
DETAILED_G = {"gpi_str": 16.0, "th_gpi": 0.2, "ctx_th": 1.25, "stn_ctx": 2.0, "gpi_stn": 12.5}
DETAILED_T = {"ctx": 0.11, "gpi": 1.35, "stn": -0.08, "th": -0.185}
DETAILED_SIGMA = {"ctx": 0.03, "str": 0.005, "gpi": 0.05, "th": 0.05, "stn": 0.02}

# Movement inputs, Fig. 8 caption and Eq. 9
H_CTX, H_STR, D_MVT, D_STR = 0.15, 0.001, 500.0, 200.0

# Ours: we didn't find the factor from activity to spikes/s. In the reduced model, A_STN = -T_STN = 0.1 while the cortex is silent,
# and the text gives the STN 25 spikes/s at rest. Fixed from that pair before any run, and used everywhere.
RATE_PER_UNIT = 250.0
GAIN = 1.0  # beta. Ours: we didn't find a value. With 1, Eqs. 1-6 give the steady states of Eqs. 26-28


@dataclass(frozen=True)
class Readings:
    """Choices of ours that can be changed."""

    noise: str = "per_step"  # each step draws a new input of SD sigma; "density": SD sigma * sqrt(1 ms / dt)
    k_gpi_str: int = K_SIM["gpi_str"]

    def __post_init__(self):
        if self.noise not in ("per_step", "density"):
            raise ValueError(f"unknown reading: {self}")


@dataclass(frozen=True)
class Params:
    g: dict[str, float]
    threshold: dict[str, float]
    n: int = 1  # neurons per population and circuit; 1 is the reduced model's all-to-all limit
    k: dict[str, int] = field(default_factory=lambda: dict.fromkeys(PROJECTIONS, 1))
    str_threshold_sd: float = 0.0
    sigma: dict[str, float] = field(default_factory=lambda: dict.fromkeys(POPULATIONS, 0.0))
    noise: str = "per_step"
    delays: dict[str, float] = field(default_factory=lambda: dict(DELAYS))
    tau: float = TAU
    mu: float = MU
    gamma: float = GAMMA

    @property
    def g_plus(self) -> float:  # Eq. 15
        return self.g["ctx_th"] * self.g["th_gpi"] * self.g["gpi_str"] * self.g["str_ctx"]

    @property
    def g_minus(self) -> float:  # Eq. 16
        return self.g["ctx_th"] * self.g["th_gpi"] * self.g["gpi_stn"] * self.g["stn_ctx"]


def striatal_threshold(dopamine: float) -> float:
    """Eq. 10. Dopamine in % of normal."""
    return -0.02 + 0.03 * (1.0 - 1.1 / (1.0 + 0.1 * math.exp(-0.03 * (dopamine - 100.0))))


def corticostriatal(dopamine: float) -> float:
    """Eq. 11."""
    return 0.75 / (1.0 + math.exp(-0.09 * (dopamine - 60.0)))


def reduced(g_str_ctx: float, **changes) -> Params:
    return Params(g=REDUCED_G | {"str_ctx": g_str_ctx}, threshold=dict(REDUCED_T), **changes)


def detailed(dopamine: float, readings: Readings = Readings(), n: int = N_SIM) -> Params:
    """The noisy random network. `n` below 1000 is for tests: the K are scaled by the same factor."""
    if not 0.0 <= dopamine <= 100.0:
        raise ValueError("dopamine is a percentage of normal, 0 to 100")
    t = striatal_threshold(dopamine)
    k = K_SIM | {"gpi_str": readings.k_gpi_str}
    return Params(g=DETAILED_G | {"str_ctx": corticostriatal(dopamine)}, threshold=DETAILED_T | {"str": t}, n=n,
                  k={p: max(1, round(v * n / N_SIM)) for p, v in k.items()}, str_threshold_sd=abs(t) / 2,
                  sigma=dict(DETAILED_SIGMA), noise=readings.noise)
