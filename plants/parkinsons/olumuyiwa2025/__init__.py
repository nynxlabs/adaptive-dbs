"""E-I network with learning E-to-I synapses (Olumuyiwa & Kumar 2025). See README.md."""
from .model import Network, pulse_train, reach
from .params import Readings, Stimulation

__all__ = ["Network", "Readings", "Stimulation", "pulse_train", "reach"]
