"""Constants of Moehlis, Zimet & Rajabi 2026 (Front Control Eng 7:1988350), each with its place in the paper.

Units: mV, ms, mS/cm^2, uF/cm^2, uA/cm^2.
"""
from __future__ import annotations

# The neuron's constants (Supplementary Appendix) and its 200 Fourier terms (Section 2.3) are those of
# plants/parkinsons/zimet2025/params.py; the tests check them against this paper's values.
C = 1.0

I_B = 10.0  # Section 2.3: baseline current

# Section 3.2: population
N = 100
ALPHA = 0.04  # coupling strength, mS/cm^2
NOISE_D = 0.7
G_SYN, E_SYN, TAU_SYN = 0.06, 0.0, 2.0  # chemical synapses

SPIKE_MV = 0.0  # Section 3.2 for the synapses; ours for which voltage maxima count as spikes
