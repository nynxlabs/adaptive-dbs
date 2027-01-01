"""Values from Nair & Chakravarthy 2024 (Brain Sci 14:620, CC BY 4.0), with where each is printed.

"S" is the supplement. Units: mV, ms, pA. README.md lists what we didn't find or haven't chosen yet.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Izhikevich:
    a: float
    b: float
    c: float
    d: float


# S Table 1 has two sets. We haven't chosen yet which one goes to the STN and which to the GPe, so they're
# numbered in the table's order.
CELL_1 = Izhikevich(a=0.005, b=0.265, c=-65.0, d=1.5)
CELL_2 = Izhikevich(a=0.1, b=0.2, c=-65.0, d=2.0)

# S Table 1: reversal potentials (mV) and decay times (ms)
E_REV = {"ampa": 0.0, "nmda": 0.0, "gaba": -60.0}
TAU = {"ampa": 6.0, "nmda": 160.0, "gaba": 4.0}

# S Table 1: gains. A_D1 and A_D2 are used as in Eq. 39, A_GPE as in Eq. 10. A_D2 is the value for healthy
# and tremor; for rigidity the paper gives a range, below 0.4.
A_D1 = 7.5
A_D2 = 2.0
A_GPE = 1.0

# S Table 1: external currents (pA), magnesium (nM), and peak strengths within the STN and within the GPe.
# S Tables 2 and 3, below, give these strengths by condition. We haven't chosen which to use where.
I_EXT = {"stn": 20.0, "gpe": 4.5}
MG_NM = 1.0
W_MAX = {"stn": 0.51, "gpe": 1.0}


@dataclass(frozen=True)
class Condition:
    """One column of S Table 2 or 3. da_low None: no limit, or none given (all of S Table 3)."""

    w_stn_max: float
    w_gpe_max: float
    r_stn: float
    r_gpe: float
    w_sg: float
    w_gs: float
    da_low: float | None = None


# S Table 2, by behaviour (hc: healthy controls)
BEHAVIOUR = {
    "hc": Condition(1.0, 1.5, 0.11, 20.0, 9.0, 210.0),
    "bradykinesia": Condition(0.11, 1.0, 10.0, 0.22, 7.92, 29.7, da_low=0.5),
    "rigidity": Condition(0.11, 1.0, 10.0, 0.22, 7.92, 5.0, da_low=0.5),
    "tremor": Condition(2.0, 3.0, 2.0, 10.0, 10.0, 1.0, da_low=0.5),
}

# S Table 3, by the STN's spectrum
SPECTRUM = {
    "normal": Condition(1.0, 1.5, 0.11, 20.0, 9.0, 210.0),
    "theta_beta": Condition(2.0, 3.0, 2.0, 10.0, 10.0, 1.0),
    "single_beta": Condition(0.11, 1.0, 5.0, 0.22, 7.92, 29.7),
}

# § 3.5-3.6, S Table 4. We haven't chosen an amplitude yet.
DBS_PULSE_WIDTH_MS = 0.1
DBS_FREQUENCY_TREMOR_HZ = 130.0

# § 2.2: one step of the motor-cortex loop, not of the spiking network
DT_LOOP_S = 0.0125
