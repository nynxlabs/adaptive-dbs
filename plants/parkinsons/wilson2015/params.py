"""The two neurons of Wilson & Moehlis (2015), with the place each value comes from.

The paper points to two earlier papers for the cells' equations. We couldn't read those, so the equations and most constants come from
similar work: other open papers that use the same cells. Units: mV, ms, mS/cm^2, uA/cm^2, and C = 1 uF/cm^2 for both cells.
"""
from dataclasses import dataclass, replace

import numpy as np

# Rajabi, Gibou & Moehlis (2025), Biol Cybern 119:9, Eqs. 1-11
G_NA, G_K, G_L = 120.0, 36.0, 0.3
V_NA, V_K, V_L = 50.0, -77.0, -54.4

# Spiliotis et al. (2022), Biol Cybern 116:93-116, Table 2; Alavi et al. (2022), Sci Rep 12:7845, Table 4, has the
# same values; g_K and E_K are from the first only
TC_G_L, TC_G_NA, TC_G_K, TC_G_T = 0.05, 3.0, 5.0, 5.0
TC_E_L, TC_E_NA, TC_E_K, TC_E_T = -70.0, 50.0, -90.0, 0.0


@dataclass(frozen=True)
class Neuron:
    kind: int  # which equations: 0 thalamic (V, h, r), 1 two-variable Hodgkin-Huxley (V, n)
    I_b: float  # baseline current, uA/cm^2
    rate_hz: float  # the rate the paper prints for it, without input or noise. For checks, never used in a simulation
    tau_r_scale: float = 1.0  # thalamic only: tau_r = scale * (28 + exp(-(V + 25)/10.5))

    def at(self, I_b: float) -> "Neuron":
        """The same cell at another baseline current; its printed rate no longer applies."""
        return replace(self, I_b=I_b, rate_hz=float("nan"))


THALAMIC = Neuron(kind=0, I_b=1.93, rate_hz=60.0)  # Results, after Eq. 1. tau_r as Alavi et al. print it
THALAMIC_FAST_R = replace(THALAMIC, tau_r_scale=0.4)  # the other choice: Yuan & Li (2022), Sci Rep 12:13938, dr/dt x 2.5
HODGKIN_HUXLEY = Neuron(kind=1, I_b=10.0, rate_hz=84.7)  # Results, after Eq. 10

MAX_CLUSTERS = 5  # Figs. 5 and 10 leave out regions with more than five clusters

# Eq. 9 and the text after it: +K mean(s) (V - V_G) on the right-hand side of the voltage equation
SYN = {"alpha2": 2.0, "V_T": -37.0, "sigma_T": 2.0, "beta2": 0.1, "V_G": 60.0, "K": 0.015}


def pulse(kind: int, S: float, dt: float) -> np.ndarray:
    """One stimulation pulse, current per integration step (uA/uF). Thalamic: S for 100 us, then -S/5 for 500 us (charge-balanced;
    text after Eq. 2, and Fig. 1 draws the positive part first). Hodgkin-Huxley: S for 100 us (text after Eq. 10)."""
    n = round(0.1 / dt)
    if abs(n * dt - 0.1) > 1e-9:
        raise ValueError("dt must divide 0.1 ms")
    return np.concatenate([np.full(n, S), np.full(5 * n, -S / 5.0)]) if kind == 0 else np.full(n, float(S))
