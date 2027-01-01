"""The basal ganglia network of Lindahl & Hellgren Kotaleski (2016), written from the paper alone."""
from .controlled import Lindahl2016Plant
from .model import Network
from .params import DOP_LESION, DOP_NORMAL, NetworkParams, Numerics, PlantConfig

__all__ = ["Lindahl2016Plant", "Network", "NetworkParams", "Numerics", "PlantConfig", "DOP_LESION", "DOP_NORMAL"]
