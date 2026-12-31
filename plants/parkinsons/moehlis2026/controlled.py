"""The population behind the shared `Plant` interface: `plants/parkinsons/zimet2025/controlled.py` with this paper's population.

A command sets the current (signed, uA/cm^2), held for `hold_ms`, and every held step is reported as a pulse.
"""
from __future__ import annotations

from plants.parkinsons.zimet2025 import AMPLITUDE_UNITS, MEAN_V, SPIKES, ZimetPlant

from .population import Population

__all__ = ["AMPLITUDE_UNITS", "MEAN_V", "MoehlisPlant", "SPIKES"]


class MoehlisPlant(ZimetPlant):
    """`MoehlisPlant(config, seed, max_current=...)`. The paper sets no limit of its own on the unconstrained
    stimulus, so the largest current the plant accepts is yours to give."""

    population_type = Population
