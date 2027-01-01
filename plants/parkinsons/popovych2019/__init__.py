"""STN-GPe network of 200 + 200 conductance-based neurons (Popovych & Tass 2019), from the paper alone."""
from .controlled import PlantConfig, Popovych2019Plant
from .model import Network
from .params import GPE, STN, NetworkParams, Numerics, PulseShape

__all__ = ["GPE", "STN", "Network", "NetworkParams", "Numerics", "PlantConfig", "Popovych2019Plant", "PulseShape"]
