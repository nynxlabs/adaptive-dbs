"""An excitatory-inhibitory network of 1,000 exponential integrate-and-fire cells with timed pulses (Ahmadi et al. 2026). See README.md."""
from .model import Network, Wiring
from .params import Readings

__all__ = ["Network", "Readings", "Wiring"]
