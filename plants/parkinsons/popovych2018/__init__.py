"""STN-GPe network under smooth multisite stimulation (Popovych & Tass 2018), from the paper alone."""
from .controlled import MultisiteConfig, MultisitePlant
from .params import IRREGULAR, PERIODIC, WEAK

__all__ = ["IRREGULAR", "PERIODIC", "WEAK", "MultisiteConfig", "MultisitePlant"]
