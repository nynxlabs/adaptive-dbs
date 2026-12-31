"""Phase pairs and coupled populations of reduced Hodgkin-Huxley neurons (Moehlis, Zimet & Rajabi 2026). See README.md."""
from .controlled import AMPLITUDE_UNITS, MEAN_V, SPIKES, MoehlisPlant
from .neurons import Cycle, cycle
from .pairs import fitted_exponent, phase_difference
from .population import Population, PopulationConfig, order_parameter, phases

__all__ = [
    "AMPLITUDE_UNITS",
    "Cycle",
    "MEAN_V",
    "MoehlisPlant",
    "Population",
    "PopulationConfig",
    "SPIKES",
    "cycle",
    "fitted_exponent",
    "order_parameter",
    "phase_difference",
    "phases",
]
