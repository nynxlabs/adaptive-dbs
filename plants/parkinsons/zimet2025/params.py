"""Constants of Zimet, Rajabi & Moehlis 2025 (Front Netw Physiol 5:1646391), each with its place in the paper.

Units: mV, ms, mS/cm^2, uF/cm^2, uA/cm^2.
"""
from __future__ import annotations

# Supplementary Appendix, Hodgkin-Huxley Equations (both neuron models)
G_NA, G_K, G_L = 120.0, 36.0, 0.3
V_NA, V_K, V_L = 50.0, -77.0, -54.4
C = 1.0
H_PLUS_N = 0.8  # Supplementary Appendix, Reduced Hodgkin-Huxley Equations: h = 0.8 - n

I_B = 10.0  # Section 2.2: baseline current of both models

# Section 2.2 and the Fig. 2-5 captions
Z_D = 0.5  # sinusoidal and SNIPER curves
OMEGA = 1.0  # rad per time unit, the same two curves
HARMONICS = {"full": 10, "reduced": 200}  # Fourier terms kept of each neuron's response curve

# Section 3.2
N = 100
COUPLING = 0.04  # alpha
NOISE_D = 0.7
DURATION_MS = 350.0

SPIKE_MV = 0.0  # ours: a voltage peak above this, or an upward crossing of it, is a spike
