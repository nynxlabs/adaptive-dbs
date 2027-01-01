"""Constants of the Bahadori-Jahromi et al. (2023) network, each with its table or equation.

Front Hum Neurosci 16:1013155 (CC BY 4.0). Units inside the model: mV, ms, pA/um^2, nS/um^2, C_m = 1 pF/um^2, so
g (nS/um^2) x V (mV) is pA/um^2 and dividing by C_m gives mV/ms.

The network needs some values we didn't find in the paper. They're the fields of `Gaps`, which
have no defaults: whoever runs the network has to state them.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

CM = 1.0  # pF/um^2, Eq. 1

POPULATIONS = ("d1", "d2", "stn", "gpe", "gpi", "th")
N = {"d1": 85, "d2": 85, "stn": 137, "gpe": 17, "gpi": 17, "th": 140}  # §2.1

# Table 1
P_CONNECT = {"stn_gpe": 0.40, "stn_gpi": 0.40, "gpe_stn": 0.07, "gpe_gpi": 0.06,
             "gpe_gpe": 0.45, "d1_gpi": 0.375, "d2_gpe": 0.375, "gpi_th": 0.70}
PATHWAYS = tuple(P_CONNECT)

# Table 1, nS/um^2
_G_NORMAL = {"stn_gpe": 0.82, "stn_gpi": 0.15, "gpe_stn": 0.14, "gpe_gpi": 1.39,
             "gpe_gpe": 0.61, "d1_gpi": 0.225, "d2_gpe": 0.221, "gpi_th": 0.03}
G_SYN = {"normal": _G_NORMAL, "pd": {**_G_NORMAL, "gpe_gpe": 0.25, "d1_gpi": 0.08, "d2_gpe": 0.66}}

# §2.1, pA/um^2
I_APP = {"normal": {"stn": 18.0, "gpe": 12.0, "gpi": 4.0},
         "pd": {"stn": 15.5, "gpe": 0.4, "gpi": 0.0}}

# Table 3, used in nS/um^2 like Table 1 (our choice, README.md)
STN = dict(gL=2.25, gK=45.0, gNa=37.5, gT=0.5, gCa=0.5, gAHP=9.0, eps=3.75e-5, kCa=22.5, k1=15.0,
           EL=-60.0, EK=-80.0, ENa=55.0, ECa=140.0)
GP = dict(gL=0.1, gK=30.0, gNa=120.0, gT=0.5, gCa=0.1, gAHP=30.0, eps=1.0e-4, kCa=20.0, k1=30.0,
          EL=-55.0, EK=-80.0, ENa=55.0, ECa=120.0)
TH = dict(gL=0.05, gK=5.0, gNa=3.0, gT=5.0, EL=-70.0, EK=-90.0, ENa=50.0, ET=0.0)

# Table 2: theta, sigma[, tau0, tau1, theta_tau, sigma_tau, Q]; we use Q as Eq. 3's phi
STN_KIN = dict(m=(-30.0, 15.0), h=(-39.0, -3.1, 1.0, 500.0, -57.0, -3.0, 0.75),
               n=(-32.0, 8.0, 1.0, 100.0, -80.0, -26.0, 0.75),
               r=(-67.0, -2.0, 7.1, 17.5, 68.0, -2.2, 0.5), a=(-63.0, 7.8), s=(-39.0, 8.0),
               b=(0.4, -0.1))
GP_KIN = dict(m=(-37.0, 10.0), h=(-58.0, -12.0, 0.05, 0.27, -40.0, -12.0, 0.05),
              n=(-50.0, 14.0, 0.05, 0.27, -40.0, -12.0, 0.1), r=(-70.0, -2.0, 30.0, 0.0, 0.0, 1.0, 1.0),
              a=(-57.0, 2.0), s=(-35.0, 2.0))
# `th_inactivation` (model.py) picks the sign of h and r
TH_KIN = dict(m=(-37.0, 7.0), h=(-41.0, 4.0), r=(-84.0, 4.0), p=(-60.0, 6.2))

# Table 4: g, E, then V_x, k_x[, tau0, V_tau, k_tau] per gate
MSN_CURRENTS = dict(
    Kir=dict(g=0.15, E=-90.0, m=(-100.0, -10.0)),
    Af=dict(g=0.09, E=-73.0, m=(-33.1, 7.5, 1.0), h=(-70.4, -7.6, 25.0)),
    As=dict(g=0.32, E=-85.0, m=(-25.6, 13.3, 131.4, -37.4, 27.3), h=(-78.8, -10.4)),
    Krp=dict(g=0.42, E=-77.5, m=(-13.4, 12.1, 206.0, -53.9, 26.5), h=(-55.0, -19.0)),
    NaP=dict(g=0.02, E=45.0, m=(-47.8, 3.1, 1.0)),
    NaS=dict(g=0.11, E=40.0, m=(-16.0, 9.4, 637.8, -33.5, 26.3)))
# "Similar to those used for modeling the STN neurons" (§2.2.4): we read that as the STN's
# values; phi = 1 means no temperature scaling
MSN_LEAK_NA_K = dict(gL=STN["gL"], gK=STN["gK"], gNa=STN["gNa"], EL=STN["EL"], EK=STN["EK"],
                     ENa=STN["ENa"], phi=1.0)

# Table 5: theta_H, sigma_H, theta
SYN_GATE = {"stn": (-39.0, 8.0, 30.0), "gp": (-57.0, 2.0, 20.0), "msn": (-42.0, 5.0, 18.0)}

# Eq. 17: pA/um^2, ms, ms
I_SM = dict(amp=8.0, period_ms=166.0, width_ms=5.0)
# Eq. 18: mA, Hz, ms
DBS = dict(amp=2.0, freq_hz=130.0, width_ms=5.0)
# Eq. 25: levels and ms
BIPHASIC = dict(cathodic=-10.0, anodic=1.0, pw_ms=0.5, gw_ms=4.5, anodic_pws=10.0)
# §2.4, §2.5
BETA_BAND_HZ = (15.0, 30.0)
TS_MS = 50.0


@dataclass(frozen=True)
class Gaps:
    """What the network needs and we didn't find in the paper. No defaults, on purpose.

    a_*, b_*  1/ms       opening and closing rates of Eq. 16 per presynaptic type
    e_exc     mV         reversal of the STN's synapses
    e_inh     mV         reversal of every other synapse (one value for all)
    i_ctx     pA/um^2    constant cortical current into every MSN, the same for D1 and D2 and in
                         both states ("simplified as an external current", §4)
    """

    a_stn: float
    b_stn: float
    a_gp: float
    b_gp: float
    a_msn: float
    b_msn: float
    e_exc: float
    e_inh: float
    i_ctx: float

    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, float(getattr(self, f.name)))
        for name in ("a_stn", "b_stn", "a_gp", "b_gp", "a_msn", "b_msn"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive rate (1/ms)")
        if self.e_exc <= self.e_inh:
            raise ValueError("e_exc must lie above e_inh")


GAP_NAMES = tuple(f.name for f in fields(Gaps))
