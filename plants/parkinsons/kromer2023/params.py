"""The constants of Kromer, Bokil & Tass (2023), Front Neuroinform 17:1217786, with their places.

Units: mV, ms, pA, nS, pF, so k (nS/mV) times mV squared is pA. Rates in the paper are in Hz; `HZ` turns
them into 1/ms. Coordinates run over [-L/2, L/2] with L = 1 (§2.1.3).

Our choices are listed in README.md. numba keeps compiled code that has MG, E_REV and MSN_RESPONSE built in: after
editing one of them here, delete this folder's `__pycache__`.
"""
from __future__ import annotations

HZ = 1e-3                       # 1/ms

# §2.1.1 and Fig. 1A: cells in each population
N_CELLS = {"ctx": 1000, "msn": 1000, "stn": 100, "gpe": 300}
R_CTX_HZ, R_MSN_HZ = 4.0, 0.67  # §2.1.1: baseline rates of the Poisson generators

# Table 1. c is the voltage after a spike, so mV.
GPE = {"C": 68.0, "k": 0.943, "vr": -53.0, "vt": -44.0, "bias": 64.0, "a": 0.0045, "b": 3.895,
       "vpeak": 25.0, "c": -58.36, "d": 0.353, "theta": 3.0}
STN = {"C": 23.0, "k": 0.439, "vr": -56.2, "vr2": -60.0, "vt": -41.4, "bias": 56.1, "w": 0.1,
       "a": 0.021, "b": 4.0, "a2": 0.123, "b2": 0.015, "vpeak": 15.4, "c": -47.7, "d": 17.1, "d2": -68.4,
       "theta": 0.5}
C_REL_SD = 0.1                  # §2.1.1: capacitances are Gaussian, SD 0.1 of the mean

# Table 2: decay times, delays (ms), reversal potentials (mV). NMDA has a rise and a decay time.
TAU = {"ctx_stn": 2.0, "stn_gpe": 2.0, "nmda_rise": 2.0, "nmda_decay": 100.0, "gpe_gpe": 5.0, "msn_gpe": 5.0,
       "gpe_stn": 8.0}
DELAY = {"ctx_stn": 1.0, "stn_gpe": 1.0, "gpe_gpe": 5.0, "msn_gpe": 7.4, "gpe_stn": 1.0, "ctx_msn": 10.5}
E_REV = {"glu": 0.0, "gpe_gpe": -85.0, "msn_gpe": -85.0, "gpe_stn": -84.0}
NMDA_SHARE = {"ctx_stn": 0.6, "stn_gpe": 0.36}      # Table 2: G_NMDA as a share of G_AMPA
MG = {"factor": 0.28, "slope": 0.062}               # Eq. 6

# Tables 2 and 3: outgoing connections per cell. STN -> GPe is 3 or 30.
N_OUT = {"ctx_stn": 3, "msn_gpe": 10, "gpe_stn": 1, "gpe_gpe": 20}

# Table 3: conductances (nS) before mu_scale, by the number of STN -> GPe connections.
G = {3: {"ctx_stn": 0.125, "gpe_stn": 1.11, "stn_gpe": 15.8, "msn_gpe": 5.81, "gpe_gpe": 0.44},
     30: {"ctx_stn": 0.125, "gpe_stn": 1.11, "stn_gpe": 1.5, "msn_gpe": 12.0, "gpe_gpe": 0.21}}
G_MSN_GPE_TEXT = 5.54           # §2.1.3: nS, 3 connections; we use it for the tuning runs
MU_SCALE = 0.85                 # Table 3, note

# §2.1.3: the two disturbed networks
D_SHARE, D_SHIFT = 0.1, 0.15    # D-network: 10% of connections, moved by 0.15 L
JITTER = {"ctx": 1e-4, "msn": 1e-4, "stn": 1e-3, "gpe": 1e-3}   # largest random coordinate offset, L

# §2.2: cortical stimulation
SIGMA_S = 0.05 / 3.141592653589793      # width of the stimulus profile, Eq. 10
PERIOD_S = 1.7                          # one pulse (or pair) every 1.7 s
N_PULSES = 500
MSN_RESPONSE = {"eta": 0.145, "mu": 2.1, "sigma": 0.7, "t_start": 100.0, "t_end": 300.0}   # Eq. 12; sigma = mu/3

DT_MS = 0.05                    # §2.3, Euler-Maruyama

# §2.1.3: the paper's own tuning runs, all before mu_scale. Mean rates (Hz) of the center third of the cells.
TUNING_TARGETS = {"stn_alone": 20.7, "stn_poisson_gpe": 11.8, "gpe_no_gaba_3": 47.1, "gpe_no_gaba_30": 47.0,
                  "full_3_stn": 13.6, "full_3_gpe": 30.5, "full_30_stn": 11.8, "full_30_gpe": 30.4}
POISSON_STN_HZ, POISSON_GPE_HZ = 11.8, 30.4         # §2.1.3: stand-ins for the STN and GPe while tuning
