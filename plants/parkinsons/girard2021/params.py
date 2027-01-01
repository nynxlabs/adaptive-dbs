"""Constants of Girard, Liénard, Gutierrez, Delord & Doya (2021), each with its section or table.

Eur J Neurosci 53:2254 (CC BY 4.0). Units: mV, ms, Hz, um unless a name says otherwise.

The paper studies fifteen versions of its network. The `*_RANGE` tables hold the lowest and highest value over
them: limits to check a value against, not values to simulate with. `None` marks a connection we didn't find a
range for. README.md lists what else we didn't find.
"""
from __future__ import annotations

NUCLEI = ("MSN", "FSI", "STN", "GPe", "GPi")                # GPi stands for GPi/SNr
INPUTS = ("CSN", "PTN", "CMPf")

CELLS_PER_CHANNEL = {"MSN": 10576, "FSI": 212, "STN": 32, "GPe": 100, "GPi": 56}    # Table 1
INPUT_POOL = 12000                       # Table 2, note. We didn't find whether it's per channel or in total
REDUNDANCY = 3                           # section 2.3: synapses per connected pair

REST_HZ = {"CSN": 2.0, "PTN": 15.0, "CMPf": 4.0}            # Table 1
MAX_HZ = {"CSN": 20.0, "PTN": 46.0, "CMPf": 34.0}           # sections 3.2, 3.3
SELECTION_CELLS = 500                    # section 3.3: inputs raised per channel, CSN and PTN

TAU_M = {"MSN": 13.0, "FSI": 16.0, "STN": 26.0, "GPe": 14.0, "GPi": 14.0}           # section 2.3
REFRACTORY = 2.0                         # section 2.3

# Table 1. We didn't find how "half-time" is defined, so no post-synaptic potential is built from these.
PSP_AMPLITUDE = {"AMPA": 1.0, "GABAA": 0.25, "NMDA": 0.025}
PSP_HALF_TIME = {"AMPA": 5.0, "GABAA": 5.0, "NMDA": 100.0}

# Table 1
R_M_OHM_CM2 = 20000.0
R_I_OHM_CM = 200.0
DENDRITE_LENGTH = {"MSN": 619.0, "FSI": 961.0, "STN": 750.0, "GPe": 865.0, "GPi": 1132.0}
DENDRITE_DIAMETER = {"MSN": 1.0, "FSI": 1.5, "STN": 1.5, "GPe": 1.7, "GPi": 1.2}

# Fig. 1a's diagram and legend: True = focused (same channel), False = diffuse (all channels)
FOCUSED = {
    ("CSN", "MSN"): True, ("CSN", "FSI"): True,
    ("PTN", "MSN"): True, ("PTN", "FSI"): True, ("PTN", "STN"): True,
    ("CMPf", "MSN"): False, ("CMPf", "FSI"): False, ("CMPf", "STN"): False, ("CMPf", "GPe"): False,
    ("CMPf", "GPi"): False,
    ("MSN", "MSN"): False, ("MSN", "GPe"): True, ("MSN", "GPi"): True,
    ("FSI", "MSN"): False, ("FSI", "FSI"): False,
    ("STN", "MSN"): False, ("STN", "FSI"): False, ("STN", "GPe"): False, ("STN", "GPi"): False,
    ("GPe", "MSN"): False, ("GPe", "FSI"): False, ("GPe", "STN"): True, ("GPe", "GPe"): False,
    ("GPe", "GPi"): False,
}

# Table 1: share of source cells that project; 1 for the rest (its footnote)
PROJECTING = {pair: 1.0 for pair in FOCUSED} | {
    ("MSN", "GPi"): 0.82, ("STN", "GPe"): 0.83, ("STN", "GPi"): 0.72, ("STN", "MSN"): 0.17, ("STN", "FSI"): 0.17,
    ("GPe", "GPe"): 0.84, ("GPe", "GPi"): 0.84, ("GPe", "MSN"): 0.16, ("GPe", "FSI"): 0.16,
}

# Table 2: boutons of one source cell in the target, lowest and highest of the fifteen versions
BOUTONS_RANGE = {pair: None for pair in FOCUSED} | {
    ("MSN", "MSN"): (209, 627), ("FSI", "MSN"): (2172, 4928), ("FSI", "FSI"): (26, 140),
    ("MSN", "GPe"): (171, 203), ("MSN", "GPi"): (166, 288),
    ("STN", "GPe"): (291, 454), ("STN", "GPi"): (159, 239), ("STN", "MSN"): (0, 109), ("STN", "FSI"): (0, 92),
    ("GPe", "GPe"): (37, 38), ("GPe", "GPi"): (16, 17), ("GPe", "STN"): (19, 20),
    ("CMPf", "MSN"): (5, 15), ("CMPf", "FSI"): (2, 4), ("CMPf", "STN"): (0, 1), ("CMPf", "GPe"): (0, 1),
    ("CMPf", "GPi"): (0, 1),
    ("CSN", "MSN"): (248, 313), ("CSN", "FSI"): (4, 9), ("PTN", "MSN"): (4, 9), ("PTN", "FSI"): (0, 1),
}

# Table 2: position along the dendrite, 0 = soma, 1 = far end
LOCATION_RANGE = {pair: None for pair in FOCUSED} | {
    ("CSN", "MSN"): (0.80, 1.00), ("PTN", "MSN"): (0.76, 1.00), ("CSN", "FSI"): (0.80, 0.96),
    ("PTN", "STN"): (0.63, 1.00), ("MSN", "MSN"): (0.64, 0.88), ("MSN", "GPe"): (0.48, 0.60),
    ("MSN", "GPi"): (0.30, 0.59), ("FSI", "MSN"): (0.00, 0.19), ("STN", "GPe"): (0.23, 0.53),
    ("STN", "GPi"): (0.45, 0.59), ("GPe", "STN"): (0.28, 0.60), ("GPe", "GPe"): (0.00, 0.01),
    ("GPe", "GPi"): (0.00, 0.15), ("CMPf", "MSN"): (0.26, 0.59), ("CMPf", "FSI"): (0.00, 0.17),
}

# Table 2: firing threshold above rest
THRESHOLD_RANGE = {"MSN": (28, 30), "FSI": (11, 21), "STN": (24, 27), "GPe": (6, 12), "GPi": (5, 7)}
