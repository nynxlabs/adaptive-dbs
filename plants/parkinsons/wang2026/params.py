"""Constants of Wang et al. (2026), each with its section, equation or table.

Brain Sciences 16(11):1173 (PMC13800911, CC BY 4.0). Units: mV, ms, mS/cm^2, uA/cm^2, uF/cm^2, Hz.

We haven't found the gating functions that go with the ionic conductances, so nothing here computes a
Hodgkin-Huxley current yet (README).
"""
from __future__ import annotations

# 2.1
CELLS = 10
POPULATIONS = ("rctx", "ictx", "d1", "d2", "stn", "gpe", "gpi", "th", "ppn")

# 2.3: presynaptic cells per postsynaptic cell, keyed (source, target)
FAN_IN = {
    ("rctx", "ictx"): 4, ("th", "rctx"): 1, ("ictx", "rctx"): 4,
    ("rctx", "d2"): 1, ("d2", "d2"): 3, ("rctx", "d1"): 1, ("d1", "d1"): 4,
    ("gpe", "gpe"): 2, ("d2", "gpe"): 10, ("stn", "gpe"): 2,
    ("gpe", "gpi"): 2, ("d1", "gpi"): 10, ("stn", "gpi"): 2,
    ("gpe", "stn"): 2, ("rctx", "stn"): 2, ("ppn", "stn"): 1,
    ("gpi", "th"): 1, ("gpi", "ppn"): 4, ("stn", "ppn"): 4,
}
EXCITATORY = frozenset({"rctx", "stn", "th", "ppn"})       # sources; 2.3, Figs. 1 and 2

# Table 1, mS/cm^2, under the names printed there.
_GP = {"na": 120.0, "k": 30.0, "l": 0.1, "t": 0.5, "ca": 0.15, "ahp": 10.0}
_MSN = {"na": 100.0, "k": 80.0, "l": 0.1, "gaba": 0.1}
G_ION = {
    "gpe": _GP, "gpi": _GP, "d1": _MSN, "d2": _MSN,
    "stn": {"na": 49.0, "k": 57.0, "a": 5.0, "lca": 15.0, "t": 5.0, "cak": 1.0, "l": 0.35},
    "th": {"na": 3.0, "k": 5.0, "l": 0.05, "t": 5.0},
    "ppn": {"na": 0.0207, "k": 0.05, "l": 0.1, "hyp": 0.4, "na_p": 35.0, "k_p": 3.2, "t": 0.15},
}
# Table 1: Izhikevich a, b, c, d
IZHIKEVICH = {"rctx": (0.02, 0.2, -65.0, 8.0), "ictx": (0.1, 0.2, -65.0, 2.0)}
V_PEAK = 30.0                                              # Eq. 6, mV

# 2.5
C_M = 1.0
E_NA, E_K, E_L = 50.0, -90.0, -60.0                        # we use them for every cell
I_APP = {"th": 1.2, "gpe": 3.0, "gpi": 3.0}                # Eqs. 1, 4

# Table 2, mS/cm^2. Pathways that differ between the states are in STATES
G_SYN = {
    ("gpe", "stn"): 0.5, ("rctx", "stn"): 0.15, ("ppn", "stn"): 0.5, ("stn", "gpe"): 0.15,
    ("d2", "gpe"): 0.5, ("stn", "gpi"): 0.15, ("d1", "gpi"): 0.5, ("d1", "d1"): 0.2,
    ("gpi", "th"): 0.112, ("rctx", "ictx"): 0.1, ("ictx", "rctx"): 0.2, ("th", "rctx"): 0.15,
    ("gpi", "ppn"): 0.3, ("stn", "ppn"): 0.08, ("gpe", "gpi"): 0.5, ("d2", "d2"): 0.2,
}
# Table 5: what separates the healthy from the Parkinsonian network, mS/cm^2. g_m is the
# striatal cells' M-current.
STATES = {
    "healthy": {"g_m": 2.6, ("rctx", "d1"): 0.07, ("rctx", "d2"): 0.07, ("gpe", "gpe"): 0.125},
    "parkinsonian": {"g_m": 1.5, ("rctx", "d1"): 0.026, ("rctx", "d2"): 0.026, ("gpe", "gpe"): 0.5},
}

# Table 3, ms
DELAY = {
    ("rctx", "d1"): 5.1, ("rctx", "d2"): 5.1, ("rctx", "ictx"): 1.0, ("ictx", "rctx"): 1.0,
    ("d1", "gpi"): 4.0, ("d2", "gpe"): 5.0, ("th", "rctx"): 5.6, ("rctx", "stn"): 5.9,
    ("gpe", "stn"): 4.0, ("d1", "d1"): 4.0, ("gpe", "gpi"): 3.0, ("gpe", "gpe"): 1.0,
    ("gpi", "th"): 5.0, ("gpi", "ppn"): 5.0, ("stn", "gpi"): 1.5, ("stn", "gpe"): 2.0,
    ("ppn", "stn"): 5.0, ("stn", "ppn"): 5.0, ("d2", "d2"): 5.0,
}

# 2.3: pathways the text lists for Eq. 8
TAU_ALPHA = 5.0                                            # ms
ALPHA_PATHS = frozenset({
    ("rctx", "d2"), ("rctx", "ictx"), ("ictx", "rctx"), ("d1", "gpi"), ("d2", "gpe"),
    ("gpe", "gpi"), ("gpe", "gpe"), ("stn", "gpi"), ("gpi", "th"), ("th", "rctx")})
# Table 4: (tau_d, tau_r), ms, per component, for Eq. 9
TAU_DEXP = {
    ("stn", "gpe"): {"ampa": (2.5, 0.5), "nmda": (90.0, 2.0)},
    ("rctx", "stn"): {"ampa": (2.49, 0.5), "nmda": (90.0, 2.0)},
    ("gpe", "stn"): {"all": (7.7, 1.1)}, ("ppn", "stn"): {"all": (2.5, 0.5)},
    ("stn", "ppn"): {"all": (2.5, 0.5)}, ("gpi", "ppn"): {"all": (7.8, 1.1)},
}
# We haven't found which waveform these three use
WAVEFORM_NOT_FOUND = frozenset({("rctx", "d1"), ("d1", "d1"), ("d2", "d2")})

# 2.5: V(0) = base + spread (u - 1), u uniform on [0, 1], mV. We haven't found the cortex's.
V_INIT = {"th": (-62.0, 2.0), "stn": (-62.0, 5.0), "gpe": (-62.0, 4.0), "gpi": (-62.0, 4.0),
          "d1": (-63.8, 2.0), "d2": (-63.8, 2.0), "ppn": (-64.0, 2.0)}

# 2.5: forward Euler
DT, T_STOP, DISCARD = 0.02, 2000.0, 200.0                  # ms
REPEATS = 5
SPIKE_THRESHOLD = -10.0                                    # mV, crossed from below

# 2.6
DBS_AMPLITUDE, DBS_WIDTH = 80.0, 0.3                       # uA/cm^2, ms
DBS_TARGETS = ("stn", "gpi", "ppn")
DBS_FREQUENCIES = tuple(float(f) for f in range(0, 131, 5))  # Hz; 27 values (2.1, abstract)

# 2.7.4, 3.1
BANDS = {"delta": (1.0, 4.0), "beta": (13.0, 30.0)}        # Hz
NW, TAPERS, WINDOW = 3.0, 5, 1800.0                        # -, -, ms

# Tables 6 and 7: (healthy, Parkinsonian, printed ratio). We haven't found their unit.
BAND_POWER = {
    "delta": {"stn": (201.5799, 168.7951, 1.1942), "gpe": (57.1951, 20.3012, 2.8173),
              "gpi": (260.6824, 174.4265, 1.4945), "ppn": (146.7163, 53.5205, 2.7413)},
    "beta": {"stn": (86.9688, 110.9295, 0.7840), "gpe": (151.1152, 258.0406, 0.5856),
             "gpi": (231.0297, 361.7385, 0.6387), "ppn": (105.8054, 144.0509, 0.7345)},
}
