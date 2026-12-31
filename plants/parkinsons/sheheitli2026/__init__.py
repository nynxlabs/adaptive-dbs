"""Synchronized bursting in a subthalamic network, alone or in a loop with GPe (Sheheitli et al. 2026). See README.md."""
from .model import Network, Wiring, isolated_cells
from .params import Readings

__all__ = ["Network", "Readings", "Wiring", "isolated_cells"]
