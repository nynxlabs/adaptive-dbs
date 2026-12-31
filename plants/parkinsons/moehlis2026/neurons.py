"""The reduced Hodgkin-Huxley neuron of the paper's Supplementary Appendix, its unforced cycle and phase response curve.

Its equations and constants are the ones we built for the group's 2025 paper, so the code is that build's
(`plants/parkinsons/zimet2025/neurons.py`). The tests write them out again from this paper's supplement.
"""
from __future__ import annotations

from plants.parkinsons.zimet2025.neurons import Cycle, reduced
from plants.parkinsons.zimet2025.population import reduced_cycle as cycle

__all__ = ["Cycle", "cycle", "reduced"]
