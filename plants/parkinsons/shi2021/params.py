"""The constants of Shi, Du & Wang (2021), each with its section, equation or table.

Neural Plasticity 2021:6640105 (PMC7984917, CC BY 4.0). Units: mV, ms, uA/cm^2 for currents, Hz.

The first part is from the paper itself. For the cells and most synaptic constants it points to another
paper (Section 2.2); what we took from there, and what is ours, is at the bottom.
"""
from __future__ import annotations

from plants.parkinsons.so2012 import params as _so

# 2.1
CELLS = 10
POPULATIONS = ("stn", "gpe", "gpi")
# 2.1: presynaptic cells per postsynaptic cell, chosen at random
FAN_IN = {("gpe", "stn"): 2, ("gpe", "gpe"): 2, ("stn", "gpe"): 2, ("gpe", "gpi"): 2, ("stn", "gpi"): 2}

# Table 1, uA/cm^2
I_APP = {
    "healthy": {"stn": 33.0, "gpe": 20.0, "gpi": 23.0},
    "parkinsonian": {"stn": 23.0, "gpe": 7.0, "gpi": 17.0},
}
I_STR_GPI = -2.0                         # 2.5, uA/cm^2
I_STR_GPE_RANGE = (-14.0, 0.0)           # 3.1.1: the range of the paper's sweep

# Eq. 5, per ms^2, per ms, per ms^2
ALPHA_DRIVE, ALPHA_DAMPING, ALPHA_STIFFNESS = 0.0234, 0.4, 0.04
SPIKE_THRESHOLD = -10.0                  # 2.2, mV: when a presynaptic cell counts as spiking

# Eq. 7
V_CAT = 0.0                              # mV
G_EX_AMPLITUDE = 0.01                    # mS/cm^2, like g_min
G_MIN_MAX = 1.2                          # 3.2.1: the top of the paper's sweep
CORTEX_HZ = {"theta": 5.0, "beta": 25.0, "gamma": 60.0}  # Figs. 7-12 captions

# 2.5: forward Euler
DT = 0.01                                # ms
DISCARD = 500.0                          # ms

# ---- From the paper's ref. 37, So, Kent & Grill (2012), where it sends its readers for these values: taken
# whole from our build of that paper (Appendix A, Tables 2-4 and 6). Both GP populations share one cell.
# Capacitance 1 uF/cm^2.
G_SYN = {k: _so.G_SYN[k] for k in ("stn_gpe", "stn_gpi", "gpe_stn", "gpe_gpe", "gpe_gpi")}   # mS/cm^2
E_SYN = {k: _so.E_SYN[k] for k in G_SYN}                                                       # mV
FIRST = _so.FIRST                                                                              # Eq. 6

# How long u(t) of Eq. 5 lasts. We didn't find it in the paper. "while_above" is the default, from similar
# work: Ji & Lao (2026), Eq. 2.5, for the same synapse. The other two are options of ours.
U_READINGS = ("while_above", "one_step", "jump")

# ---- Ours: we didn't find these.
V0_RANGE = _so.V0_RANGE                  # mV, uniform starting voltages
RECORD_MS = 0.1                          # ms between voltage samples
