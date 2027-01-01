"""The three couplings of Popovych & Tass 2018 (Front Physiol 9:46, CC BY 4.0).

Equations, wiring and Table S1 are the ones `plants/parkinsons/popovych2019` implements, checked
against this paper's own text and supplement. The filter's period T is the 102 ms of section 2.3 at the middle coupling;
we didn't find one for the other two, so ours come from the printed burst rates, 9.91 and 9.06 Hz (section 2.2).
"""
from __future__ import annotations

from plants.parkinsons.popovych2019 import NetworkParams

WEAK = NetworkParams(g_sg=0.4, g_gs=1.28, filter_period_ms=1000.0 / 9.91)        # weak, intermittent synchrony
IRREGULAR = NetworkParams(g_sg=0.4, g_gs=1.38, filter_period_ms=102.0)           # synchronized, irregular intervals
PERIODIC = NetworkParams(g_sg=0.4, g_gs=1.7, filter_period_ms=1000.0 / 9.06)     # synchronized, period-2 intervals
