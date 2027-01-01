"""The constants of So, Kent & Grill (2012), with where each one is in the paper.

Units (Appendix A): mV, mS/cm2, uA/cm2, ms; the membrane capacitance is 1 uF/cm2 for every cell.
Values we didn't find in the paper are at the bottom, marked as ours.
"""
from __future__ import annotations

POPS = ("stn", "gpe", "gpi", "th")
N_CELLS = 100             # §2.1: cells per population
DT_MS = 0.01              # §2.1: forward Euler
CM = 1.0                  # Appendix A

# ---- cells. A gate x_inf = 1 / (1 + exp(-(v - theta) / k)); k < 0 falls with voltage.
# Table 1, thalamic cell
TH = {"gL": 0.05, "EL": -70.0, "gNa": 3.0, "ENa": 50.0, "gK": 5.0, "EK": -75.0, "gT": 5.0, "ET": 0.0,
      "m": (-37.0, 7.0), "h": (-41.0, -4.0), "p": (-60.0, 6.2), "r": (-84.0, -4.0)}
# tau_h = 1 / [0.128 exp(-(v+46)/18) + 4 / (1 + exp(-(v+23)/5))]; tau_r = 0.15 [28 + exp(-(v+25)/10.5)]

# Table 2, STN cell
STN = {"gL": 2.25, "EL": -60.0, "gNa": 37.0, "ENa": 55.0, "gK": 45.0, "EK": -80.0, "gT": 0.5, "ET": 0.0,
       "gCa": 2.0, "ECa": 140.0, "gAHP": 20.0, "EAHP": -80.0, "k1": 15.0,
       "m": (-30.0, 15.0), "h": (-39.0, -3.1), "n": (-32.0, 8.0), "a": (-63.0, 7.8), "r": (-67.0, -2.0),
       "c": (-20.0, 8.0), "b": (0.4, 0.1),
       "phi_h": 0.75, "phi_n": 0.75, "phi_r": 0.2, "phi_c": 0.08, "eps": 3.75e-5, "kCa": 22.5}
# tau_h = 1 + 500 / [1 + exp(-(v+57)/-3)]; tau_n = 1 + 100 / [1 + exp(-(v+80)/-26)]
# tau_r = 7.1 + 17.5 / [1 + exp(-(v+68)/-2.2)]; tau_c = 1 + 10 / [1 + exp((v+80)/26)]

# Table 3, GPe and GPi cells
GP = {"gL": 0.1, "EL": -65.0, "gNa": 120.0, "ENa": 55.0, "gK": 30.0, "EK": -80.0, "gT": 0.5, "ET": 0.0,
      "gCa": 0.15, "ECa": 120.0, "gAHP": 10.0, "EAHP": -80.0, "k1": 10.0,
      "m": (-37.0, 10.0), "h": (-58.0, -12.0), "n": (-50.0, 14.0), "a": (-57.0, 2.0), "r": (-70.0, -2.0),
      "s": (-35.0, 2.0),
      "phi_h": 0.75, "phi_n": 0.75, "phi_r": 0.2, "tau_r": 30.0, "eps": 1e-4, "kCa": 15.0}
# tau_h = tau_n = 0.05 + 0.27 / [1 + exp(-(v+40)/-12)]

# ---- synapses, I = g S (v - E). Table 4
G_SYN = {"stn_gpe": 0.15, "stn_gpi": 0.15, "gpe_stn": 0.5, "gpe_gpe": 0.5, "gpe_gpi": 0.5, "gpi_th": 0.17}
E_SYN = {"stn_gpe": 0.0, "stn_gpi": 0.0, "gpe_stn": -85.0, "gpe_gpe": -85.0, "gpe_gpi": -85.0, "gpi_th": -85.0}
# Table 6. STN and GPi outputs: S' = z, z' = 0.234 u - 0.4 z - 0.04 S, u marks an upward crossing of -10 mV
ALPHA = {"kick": 0.234, "dz": 0.4, "ds": 0.04, "threshold": -10.0}
# GPe outputs: S' = 2 (1 - S) H(v - 20) - 0.04 S, H(x) = 1 / (1 + exp(-(x + 57) / 2))
FIRST = {"rise": 2.0, "decay": 0.04, "shift": 20.0, "theta": -57.0, "k": 2.0}

# ---- bias currents, uA/cm2. We use Table 5's; Table 6's are an option
I_APP = {
    "table5": {"healthy": {"stn": 33.0, "gpe": 20.0, "gpi": 21.0}, "pd": {"stn": 23.0, "gpe": 7.0, "gpi": 15.0}},
    "table6": {"healthy": {"stn": 33.0, "gpe": 21.0, "gpi": 22.0}, "pd": {"stn": 23.0, "gpe": 8.0, "gpi": 16.0}},
}

# ---- inputs
SMC = {"amp": 3.5, "width_ms": 5.0, "rate_hz": 14.0, "cv": 0.2}        # §2.1
DBS = {"amp": 300.0, "width_ms": 0.3, "freq_hz": 130.0}                 # §2.1; 130 Hz: Fig. 6, 8, 10 captions

# ---- scoring, §2.2
SPIKE_TH_MV = -40.0       # thalamic spike: the voltage crosses -40 mV
WINDOW_MS = 25.0          # a burst is more than one spike within 25 ms of an input

# ---- ours: we didn't find a value
V0_RANGE = (-70.0, -50.0)   # starting voltages, uniform
