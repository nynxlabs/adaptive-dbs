"""What Popovych, Lysyansky, Rosenblum, Pikovsky & Tass 2017 (PLOS ONE 12:e0173363, CC BY 4.0) set
on the network of `plants/parkinsons/popovych2019`.

Its equations (1)-(5) and all of its Table A are the 2019 paper's (a test holds our transcription
of Table A to that plant's values). Only the GPe -> STN coupling and the LFP period differ (Methods, Model).
"""
from __future__ import annotations

from plants.parkinsons.popovych2019 import NetworkParams, Numerics

STRONG = NetworkParams(g_gs=1.7, filter_period_ms=110.0)     # synchronized
WEAK = NetworkParams(g_gs=1.28, filter_period_ms=100.0)      # weakly, intermittently synchronized

# The solver's steps, ours. Both grids hold the 130 Hz period, whole-millisecond delays and their own pulse widths
# exactly, and both record the LFP at 13 kHz.
NUMERICS = Numerics(steps_per_ms=52, record_every=4)         # PW = 0.5 ms (26 steps) and smooth signals
FINE = Numerics(steps_per_ms=65, record_every=5)             # PW = 0.2 ms (13 steps)

# Ours: the smooth signal is held for 16 steps = 4 samples = 4/13 ms
SMOOTH_HOLD_STEPS = 16
