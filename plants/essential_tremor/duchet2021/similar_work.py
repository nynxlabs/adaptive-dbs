"""The three patient fits, from the earlier paper that Duchet et al. 2021 take them from (their reference 32).

**Not from the 2021 paper.** `params.py` is how far we got going off that one. These are the similar-work step's additions,
kept apart so that the difference stays visible.

Source: Duchet, Weerasinghe, Cagnan, Brown, Bick & Bogacz (2020), J Math Neurosci 10:4 (CC BY 4.0, read as PMC7105566),
"the 2020 paper" below. Its Eq. 6 is Eq. 1 of the 2021 paper with tau for nu and theta for eta. Its Table 2 prints one
set per patient, and each set's stimulation magnitude is the 2021 paper's Table A value to every digit.
"""
from __future__ import annotations

from .params import WCParams

# Table 2, "Best parameters for the three fitted patients". Units: nu in s; zeta per sqrt(s), which follows from Eq. 6.
PATIENT_FITS = {
    1: WCParams(w_EE=6.7541, w_IE=9.4014, w_EI=9.6306, eta_E=1.4240, eta_I=-3.2345, nu_s=0.0758, beta=1.1853, zeta=0.0457),
    5: WCParams(w_EE=1.548, w_IE=26.048, w_EI=25.3384, eta_E=22.8621, eta_I=-9.9279, nu_s=0.29984, beta=2.4234, zeta=0.013707),
    6: WCParams(w_EE=2.7514, w_IE=5.2064, w_EI=24.4813, eta_E=2.9127, eta_I=-3.4008, nu_s=0.2513, beta=4.1933, zeta=0.0263),
}
TABLE_2_DELTA_E = {1: 0.001684, 5: 0.00598, 6: 0.001686}

# What the 2020 paper prints about these fits: checks, not inputs.
JACOBIANS = {1: ((11.9723, -35.0323), (34.9513, -13.1953)),   # section 6.1, per s
             5: ((-0.2252, -52.3293), (23.2880, -3.3351)),
             6: ((2.8269, -12.8784), (101.6943, -3.9789))}
DECAY_RATIO = {1: 0.019, 5: 0.051, 6: 0.016}                  # Supplementary Table 2: |sigma| / omega

# Appendix 7: live phase tracking.
RAMP_UP_PERIODS = 40       # without stimulation, then
STATS_PERIODS = 20         # the mean of E (the tracker's centre) and its standard deviation
FIRST_TRIAL_PERIODS = 200  # stimulation starts "after about 200 periods"
THRESHOLD_SD = 0.2         # a crossing has to go from below -T to above T, T = 0.2 standard deviations

# Section 7 and Appendix 6: the step the 2020 paper finished its fits with. We run the 2021 paper's 1 ms, and repeat one
# comparison at this one.
FINE_DT_S = 0.0001
