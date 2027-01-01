"""Constants of Dovzhenok & Rubchinsky (2012), PLoS ONE 7:e41598, with where each is printed.

Units as printed: mV, ms, pF/um^2, nS/um^2, pA/um^2 (so dV/dt comes out in V/s = mV/ms).
The one potential we didn't find is an argument of `Circuit`, not a constant here: see README.md.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

# Table 1, STN column. The STN's g_AHP changes with dopamine, so it's in `Strengths`, from the text.
STN = MappingProxyType(dict(
    C=1.0, I_app=32.0, g_L=2.25, g_K=45.0, g_Na=37.5, g_T=0.5, g_Ca=0.5,
    V_L=-60.0, V_K=-80.0, V_Na=55.0, V_Ca=140.0,
    tau0_n=1.0, tau1_n=100.0, theta_tau_n=-80.0, sigma_tau_n=-26.0, phi_n=0.75, theta_n=-32.0, sigma_n=8.0,
    tau0_h=1.0, tau1_h=500.0, theta_tau_h=-57.0, sigma_tau_h=-3.0, phi_h=0.75, theta_h=-39.0, sigma_h=-3.1,
    theta_m=-30.0, sigma_m=15.0,
    tau0_r=40.0, tau1_r=17.5, theta_tau_r=68.0, sigma_tau_r=-2.2, phi_r=0.2, theta_r=-67.0, sigma_r=-2.0,
    theta_a=-63.0, sigma_a=7.8, theta_b=0.4, sigma_b=-0.1, theta_s=-39.0, sigma_s=8.0,
    k_1=15.0, k_Ca=22.5, eps=3.75e-5,
))
# Table 1, GPe column. tau1_r = 0, so tau_r's theta and sigma (dashes in the table) never matter; the
# GPe has no b_inf(r) either.
GPE = MappingProxyType(dict(
    C=1.0, I_app=2.0, g_L=0.1, g_K=30.0, g_Na=120.0, g_T=0.5, g_Ca=0.15,
    V_L=-55.0, V_K=-80.0, V_Na=55.0, V_Ca=120.0,
    tau0_n=0.05, tau1_n=0.27, theta_tau_n=-40.0, sigma_tau_n=-12.0, phi_n=0.1, theta_n=-50.0, sigma_n=14.0,
    tau0_h=0.05, tau1_h=0.27, theta_tau_h=-40.0, sigma_tau_h=-12.0, phi_h=0.05, theta_h=-58.0, sigma_h=-12.0,
    theta_m=-37.0, sigma_m=10.0,
    tau0_r=30.0, tau1_r=0.0, theta_tau_r=0.0, sigma_tau_r=1.0, phi_r=1.0, theta_r=-70.0, sigma_r=-2.0,
    theta_a=-57.0, sigma_a=2.0, theta_b=0.0, sigma_b=1.0, theta_s=-35.0, sigma_s=2.0,
    k_1=30.0, k_Ca=15.0, eps=1.0e-4,
))
G_AHP_GPE = 30.0  # Table 1

# Table 1, synapse rows: ds/dt = alpha H(V_pre - theta_g)(1 - s) - beta s. We give the STN column to the
# synapses the STN makes and the feedback neuron's excitatory synapse, and the GPe column to the GPe's and
# the feedback neuron's inhibitory one (Methods, Model Neurons).
SYN_EXC = MappingProxyType(dict(theta_gH=-39.0, sigma_gH=8.0, theta_g=30.0, alpha=5.0, beta=1.0))
SYN_INH = MappingProxyType(dict(theta_gH=-57.0, sigma_gH=2.0, theta_g=20.0, alpha=2.0, beta=0.08))
V_GS, V_FS, V_SG, V_FG = -85.0, 0.0, 0.0, -85.0

# Table 2: the feedback neuron
FEEDBACK = MappingProxyType(dict(C=1.0, I_app=9.9, g_L=8.0, g_K=10.0, g_Na=20.0, V_L=-80.0, V_K=-90.0, V_Na=60.0,
                                 tau_n=1.0, theta_n=-25.0, sigma_n=5.0, theta_m=-20.0, sigma_m=15.0))
# Table 3: the thalamocortical relay neuron that replaces it in Fig. 8
RELAY = MappingProxyType(dict(
    C=1.0, I_app=0.85, g_L=0.05, g_K=5.0, g_Na=3.0, g_T=5.0, V_L=-70.0, V_K=-90.0, V_Na=50.0, V_T=0.0,
    tau1_a=0.128, theta_a=-46.0, sigma_a=18.0, tau1_b=4.0, theta_b=-23.0, sigma_b=5.0,
    tau0_r=11.2, tau1_r=0.4, theta_tau_r=-25.0, sigma_tau_r=10.5,
    theta_m=-37.0, sigma_m=7.0, theta_p=-60.0, sigma_p=6.2, theta_h=-41.0, sigma_h=4.0, theta_r=-84.0, sigma_r=4.0,
))
V_S_RELAY = -85.0  # Table 3
G_S_RELAY = 0.46  # Fig. 8 caption

TAU_S_MS, TAU_G_MS = 30.0, 50.0  # Methods, Model Neurons


@dataclass(frozen=True)
class Strengths:
    """The conductances that change with dopamine (nS/um^2): X to Y as g_XY, and the STN's g_AHP."""

    g_FG: float
    g_GS: float
    g_SF: float
    g_FS: float
    g_SG: float
    g_AHP: float


# Methods, Model Neurons
PARKINSONIAN = Strengths(g_FG=0.36, g_GS=1.39, g_SF=0.5, g_FS=0.43, g_SG=0.103, g_AHP=8.46)
NORMAL = Strengths(g_FG=0.18, g_GS=0.695, g_SF=0.25, g_FS=0.215, g_SG=0.051, g_AHP=4.23)


def dopamine(s1: float, s2: float, g_SF: float = PARKINSONIAN.g_SF) -> Strengths:
    """g = (2 - s_i) g_0 (Methods, Dopamine-dependent Parameters): s1 scales g_FG and g_GS, s2 scales g_FS,
    g_SG and the STN's g_AHP. g_SF stays at its parkinsonian value unless you give another."""
    p = PARKINSONIAN
    return Strengths(g_FG=(2 - s1) * p.g_FG, g_GS=(2 - s1) * p.g_GS, g_SF=g_SF,
                     g_FS=(2 - s2) * p.g_FS, g_SG=(2 - s2) * p.g_SG, g_AHP=(2 - s2) * p.g_AHP)


@dataclass(frozen=True)
class Circuit:
    """One circuit. `V_SF` is required because we didn't find it in the paper for the feedback neuron."""

    strengths: Strengths
    V_SF: float
    feedback: str = "simple"  # "simple" (Table 2) or "relay" (Table 3)
    tau_s_ms: float = TAU_S_MS
    tau_g_ms: float = TAU_G_MS
    stn: Mapping[str, float] = field(default_factory=lambda: dict(STN))
    gpe: Mapping[str, float] = field(default_factory=lambda: dict(GPE))

    def __post_init__(self) -> None:
        if self.feedback not in ("simple", "relay"):
            raise ValueError(f"feedback must be 'simple' or 'relay', not {self.feedback!r}")
        for name, given, table in (("stn", self.stn, STN), ("gpe", self.gpe, GPE)):
            if set(given) != set(table):
                raise ValueError(f"{name} parameters differ from Table 1's: {sorted(set(given) ^ set(table))}")

    def with_strengths(self, **changes: float) -> Circuit:
        return replace(self, strengths=replace(self.strengths, **changes))

    def with_stn(self, **changes: float) -> Circuit:
        return replace(self, stn={**self.stn, **changes})

    def with_gpe(self, **changes: float) -> Circuit:
        return replace(self, gpe={**self.gpe, **changes})


def without_stn_output(c: Circuit) -> Circuit:
    """Fig. 2C: 'removing the projection from STN to the thalamo-cortical circuits' (Results)."""
    return c.with_strengths(g_SF=0.0)


def without_feedback(c: Circuit) -> Circuit:
    """Fig. 2D: 'removal of the feedback neuron' as an input to GPe and STN (Results). It still hears the STN."""
    return c.with_strengths(g_FS=0.0, g_FG=0.0)


def relay_circuit(s1: float, s2: float) -> Circuit:
    """Fig. 8: the relay neuron in the loop."""
    return Circuit(dopamine(s1, s2, g_SF=G_S_RELAY), V_SF=V_S_RELAY, feedback="relay")
