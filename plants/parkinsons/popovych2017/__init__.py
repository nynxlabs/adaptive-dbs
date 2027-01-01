"""STN-GPe network of Popovych, Lysyansky & Tass 2017 (Sci Rep 7:1033, CC BY 4.0).

Its equations, wiring and Table S1 are the ones `plants/parkinsons/popovych2019` implements: we
checked them against this paper's own text and supplement. What differs is the GPe -> STN weight and, with it, the LFP's
period, which the LFP filter uses. So this package is two parameter sets and no equations.
"""
from __future__ import annotations

from plants.parkinsons.popovych2019 import NetworkParams

# the synchronized network (Methods: <R> about 0.69, T about 110 ms)
SYNCHRONIZED = NetworkParams(g_sg=0.4, g_gs=1.7, filter_period_ms=110.0)
# weak, intermittent synchrony (Supplement S5: <R> about 0.19, T about 100 ms)
WEAK = NetworkParams(g_sg=0.4, g_gs=1.28, filter_period_ms=100.0)

__all__ = ["SYNCHRONIZED", "WEAK"]
