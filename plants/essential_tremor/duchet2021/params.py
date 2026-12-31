"""What the Wilson-Cowan model needs (Eq. 1), and every setting Duchet et al. 2021 print.

The paper takes its three patient fits from an earlier paper (its ref. 32) and prints their stimulation magnitudes.
We didn't find the other parameters in it, so `WCParams` has no defaults. The fits from that earlier paper are kept
apart, in `similar_work.py`.
Sources below are sections of the paper or tables of its supplement.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WCParams:
    """Eq. 1. `w_PR` is the weight from population P to population R; E is the VIM, I the nRT."""

    w_EE: float
    w_IE: float
    w_EI: float
    eta_E: float   # constant input to E
    eta_I: float   # constant input to I
    nu_s: float    # time constant of both populations, s
    beta: float    # steepness of the sigmoid
    zeta: float    # noise standard deviation, activity per sqrt(s)


PATIENTS = (1, 5, 6)                                        # section 2.1
DELTA_E0 = {1: 0.001684, 5: 0.00598, 6: 0.001686}           # Table A: fitted stimulation magnitude, activity
STIM_RATIOS = {1: (1, 5, 10), 5: (0.1, 0.5, 1), 6: (1, 5, 10)}  # Fig. 6 panel titles: dE / dE0
DISCOUNTS = (-5, 0.1, 5, 10)                                # Fig. 4D legend, Fig. 6 tick labels: b

DT_S = 0.001                                                # section 2.3; Table B
BIN = {1: (0.001, 0.001), 5: (0.001, 0.0002), 6: (0.001, 0.001)}  # section 2.3: (E, I) bin
FULL_PERIODS = {1: 80, 5: 60, 6: 120}                       # section 3.1: n of Eq. 4, Runge-Kutta (4,5)
FULL_HILBERT = {"simulations": 2000, "periods": 1000}       # section 2.3
QUICK_ISOSTABLE = {1: (5, 0.001), 5: (20, 0.001), 6: (60, 0.0004)}  # Table B: n, Euler step (s)
QUICK_HILBERT = {1: (30, 35), 5: (50, 50), 6: (125, 125)}   # Table B: simulations, periods each

MAX_STIM_HZ = 10.0                                          # section 3.3.2: "roughly twice the tremor frequency"
HF_HZ = 130.0                                               # section 2.4
TRIALS, TRIAL_S = 30, 5000.0                                # section 3.4
PHASE_BINS = 12                                             # section 2.4
