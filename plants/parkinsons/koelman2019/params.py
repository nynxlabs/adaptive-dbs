"""Constants of Koelman & Lowery (2019) that its parts need, each with its section or table.

Front Comput Neurosci 13:77 (PMC6848887, CC BY 4.0). Units: mV, ms, Hz, um. Synaptic conductances are
the paper's numbers; we didn't find their unit.

The ion channels (Tables 2 and 4) aren't here, because we haven't built the cells that would use them.
"""
from __future__ import annotations

from dataclasses import dataclass

STATES = ("control", "parkinsonian")

# Model Architecture
CELLS = {"stn": 50, "gpe": 100, "ctx": 1000, "imsn": 2000}
SURROGATES = {"stn": 5, "gpe": 10}       # "an additional 10%", Poisson generators

# STN Cell Model, GPe Cell Model: afferents per postsynaptic cell, control state
AFFERENTS = {("ctx", "stn"): 20, ("gpe", "stn"): 8, ("stn", "gpe"): 10, ("gpe", "gpe"): 6,
             ("imsn", "gpe"): 30}
CTX_AFFERENTS_LEFT = 0.7                 # Modeling the Parkinsonian State


@dataclass(frozen=True)
class Synapse:
    """One row of Table 3 or 5. `None` marks a value we didn't find."""
    g: float                             # peak conductance, unit not found
    e_rev: float                         # mV, after Eq. 13
    tau_rise: float
    tau_decay: float
    delay: float
    tau_rec: float | None
    tau_facil: float | None
    u1: float | None
    min_um: float = 0.0                  # distance from the soma: min_um <= x < max_um
    max_um: float = float("inf")
    nmda: bool = False                   # Eq. 14
    gabab: bool = False                  # Eqs. 15, 16


# After Eq. 13, mV
E_GLU, E_GABAA, E_GABAB = 0.0, -80.0, -95.0

# Tables 3 and 5
SYNAPSES = {
    ("ctx", "stn", "ampa"): Synapse(4.44e-3, E_GLU, 1, 4, 5.9, 200, 1, 0.2, min_um=100),
    ("ctx", "stn", "nmda_distal"): Synapse(5.04e-3, E_GLU, 3.7, 212, 5.9, 200, 1, 0.2, min_um=100, nmda=True),
    ("ctx", "stn", "nmda_proximal"): Synapse(5.04e-3, E_GLU, 3.7, 80, 5.9, 200, 1, 0.2, max_um=120, nmda=True),
    ("gpe", "stn", "gabaa"): Synapse(18e-3, E_GABAA, 2, 7, 2.0, 400, 1, 0.2, max_um=120),
    ("gpe", "stn", "gabab"): Synapse(3.75e-3, E_GABAB, 5, 25, 2.0, 400, 1, 0.2, max_um=120, gabab=True),
    ("stn", "gpe", "ampa"): Synapse(3.75e-4, E_GLU, 1, 4, 2, 200, 800, 0.1, min_um=100),
    ("gpe", "gpe", "gabaa"): Synapse(2e-4, E_GABAA, 2, 5, 0.5, 400, 1, 0.2, max_um=200),
    ("gpe", "gpe", "gabab"): Synapse(0.4e-4, E_GABAB, 5, 25, 0.5, None, None, None, max_um=200, gabab=True),
    ("imsn", "gpe", "gabaa"): Synapse(3e-4, E_GABAA, 2, 5, 5, 1, 200, 0.3, max_um=200),
}
# GABA_B cascade, Tables 3 and 5: per ms, per ms, -, -
K3, K4, KD, HILL_N = 0.098, 6.25e-3, 1.4, 4

# Modeling the Parkinsonian State: parkinsonian value over control value
PD_G = {("gpe", "stn"): 1.5, ("stn", "gpe"): 1.5, ("gpe", "gpe"): 1.5, ("imsn", "gpe"): 1.5}
PD_U1 = {("imsn", "gpe"): 1.5}
PD_GABAB_DECAY_MS = 2.0                  # added to the GPe-STN GABA_B decay time constant
PD_HCN = 0.5                             # both cells; needs the cells, so unused here

# Mean rates, Hz
RATE = {"control": {"stn": 14.6, "gpe": 33.7, "imsn": 1.5},
        "parkinsonian": {"stn": 29.5, "gpe": 14.6, "imsn": 6.64}}
RATE_CTX = 10.0                          # one value for both states

# Oscillatory inputs
BURST_FRACTION = 0.1                     # of the population, redrawn every period
BURST_ISI = (5.0, 6.0)                   # ms

# Simulation Details, ms
DT, DISCARD, ANALYZED = 0.025, 2000.0, 4000.0
