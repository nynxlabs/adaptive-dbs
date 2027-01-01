"""Parameters of the STN-GPe network of Popovych & Tass 2019 (Sci Rep 9:10585, CC BY 4.0).

Comments name the paper's section, equation or table; "ours" marks a choice we made.
Units: mV, ms, nS/um2, pA/um2, pF/um2 (so I/Cm is mV/ms).
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class CellParams:
    """One population's column of Supplementary Table S1. `None` = no entry ("-")."""

    gL: float
    gK: float
    gNa: float
    gT: float
    gCa: float
    gAHP: float
    vL: float
    vK: float
    vNa: float
    vCa: float
    tau_h1: float
    tau_n1: float
    tau_h0: float
    tau_n0: float
    phi_h: float
    phi_n: float
    phi_r: float
    k1: float
    kCa: float
    theta_m: float
    theta_h: float
    theta_n: float
    theta_r: float
    theta_a: float
    theta_s: float
    theta_h_tau: float
    theta_n_tau: float
    theta_gH: float
    theta_g: float
    sigma_m: float
    sigma_h: float
    sigma_n: float
    sigma_r: float
    sigma_a: float
    sigma_s: float
    sigma_h_tau: float
    sigma_n_tau: float
    sigma_gH: float
    alpha: float
    beta: float
    Cm: float
    Iapp_mean: float
    Iapp_sd: float
    eps_mean: float
    eps_sd: float
    # STN only: tau_r(v) and b_inf(r)
    tau_r1: float | None = None
    tau_r0: float | None = None
    theta_r_tau: float | None = None
    sigma_r_tau: float | None = None
    theta_b: float | None = None
    sigma_b: float | None = None
    # GPe only: constant tau_r (Methods, Model)
    tau_r: float | None = None


STN = CellParams(
    gL=2.25, gK=40.0, gNa=50.0, gT=0.5, gCa=0.5, gAHP=9.0,
    vL=-60.0, vK=-80.0, vNa=55.0, vCa=140.0,
    tau_h1=500.0, tau_n1=100.0, tau_r1=17.5, tau_h0=1.0, tau_n0=1.0, tau_r0=40.0,
    phi_h=5.0, phi_n=5.0, phi_r=2.0, k1=15.0, kCa=22.5,
    theta_m=-30.0, theta_h=-39.0, theta_n=-32.0, theta_r=-67.0, theta_a=-63.0, theta_b=0.4, theta_s=-39.0,
    theta_h_tau=-57.0, theta_n_tau=-80.0, theta_r_tau=68.0, theta_gH=-39.0, theta_g=30.0,
    sigma_m=15.0, sigma_h=-3.1, sigma_n=8.0, sigma_r=-2.0, sigma_a=7.8, sigma_b=-0.1, sigma_s=8.0,
    sigma_h_tau=-3.0, sigma_n_tau=-26.0, sigma_r_tau=-2.2, sigma_gH=8.0,
    alpha=5.0, beta=1.0, Cm=1.0,
    Iapp_mean=10.0, Iapp_sd=0.015,      # Gaussian over the cells (Methods, Model)
    eps_mean=5e-5, eps_sd=0.0,
)

GPE = CellParams(
    gL=0.1, gK=30.0, gNa=120.0, gT=0.5, gCa=0.15, gAHP=30.0,
    vL=-55.0, vK=-80.0, vNa=55.0, vCa=120.0,
    tau_h1=0.27, tau_n1=0.27, tau_h0=0.05, tau_n0=0.05, tau_r=30.0,
    phi_h=0.1, phi_n=0.3, phi_r=1.0, k1=30.0, kCa=3.0,
    theta_m=-37.0, theta_h=-58.0, theta_n=-50.0, theta_r=-70.0, theta_a=-57.0, theta_s=-35.0,
    theta_h_tau=-40.0, theta_n_tau=-40.0, theta_gH=-57.0, theta_g=20.0,
    sigma_m=10.0, sigma_h=-12.0, sigma_n=14.0, sigma_r=-2.0, sigma_a=2.0, sigma_s=2.0,
    sigma_h_tau=-12.0, sigma_n_tau=-12.0, sigma_gH=2.0,
    alpha=2.0, beta=0.045, Cm=1.0,
    Iapp_mean=-4.24, Iapp_sd=0.0,
    eps_mean=0.0055, eps_sd=2e-5,       # Gaussian over the cells (Methods, Model)
)


@dataclass(frozen=True)
class NetworkParams:
    """The network around the two cell types. Every field can be changed, so the same equations
    serve other settings of this model (coupling, wiring, a rescaled time)."""

    stn: CellParams = STN
    gpe: CellParams = GPE
    n: int = 200                                  # Methods, Model: N STN and N GPe cells on rings
    g_sg: float = 0.4                             # STN -> GPe, nS/um2 (Methods, Model)
    g_gs: float = 1.38                            # GPe -> STN
    v_sg: float = 0.0                             # reversal potentials, mV (Methods, Model)
    v_gs: float = -100.0
    # Which presynaptic cells (index offsets on the ring) each cell sums over (Supplementary Fig. S1).
    # One STN cell excites one GPe cell; one GPe cell inhibits three neighbouring STN cells.
    stn_from_gpe: tuple[int, ...] = (-1, 0, 1)
    gpe_from_stn: tuple[int, ...] = (0,)
    # Eq. 6: u'' + a_d u' + w^2 u = k_f LFP, output x = u'
    filter_alpha: float = 0.008                   # 1/ms (Methods, text at Eq. 6)
    filter_kf: float = 0.008                      # 1/ms
    filter_period_ms: float = 103.0               # the LFP's mean period T: w = 2 pi / T
    time_scale: float = 1.0                       # t' = t / A (Supplement; Fig. S2 uses 1.5)

    def with_(self, **kw) -> NetworkParams:
        return replace(self, **kw)


@dataclass(frozen=True)
class PulseShape:
    """Eq. 7: -ratio for PW, a gap of GW, then +1 for ratio * PW; times the factor A(t_n).

    What doesn't fit before the next pulse is cut (Eq. 7 is defined on [t_n, t_n+1)): the recharge
    phase is complete up to GW = 1000/F - 11 PW = 5.49 ms, and gone at GW = 1000/F - PW = 7.49 ms.
    """

    frequency_hz: float = 130.0                   # Methods, HF DBS
    pw_ms: float = 0.2                            # the first, cathodic phase
    ratio: int = 10                               # 1:10 in length, 10:1 in size
    gap_ms: float = 0.0                           # 0, 2 and 5 ms in the paper's results

    @property
    def max_balanced_gap_ms(self) -> float:
        return 1000.0 / self.frequency_hz - (1 + self.ratio) * self.pw_ms


@dataclass(frozen=True)
class Numerics:
    """The solver's step, the recording, what counts as a spike, and the starting state: all ours."""

    # dt = PW / 13 = 1/65 ms. The 130 Hz period is then exactly 500 steps, PW 13, the recharge
    # phase 130, and gaps and delays in whole ms whole multiples of 65: no pulse edge falls
    # inside a step.
    steps_per_ms: int = 65
    record_every: int = 5                         # LFP samples: every 5 steps, 13 kHz
    spike_threshold_mv: float = 0.0               # upward crossing
    v0_range: tuple[float, float] = (-70.0, -50.0)  # initial v, uniform per cell; gates at v0

    @property
    def dt(self) -> float:
        return 1.0 / self.steps_per_ms
