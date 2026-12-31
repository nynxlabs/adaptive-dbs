"""Phase pairs and a coupled population of Hodgkin-Huxley-type neurons (Zimet, Rajabi & Moehlis 2025). See README.md."""
import numpy as np

from adapters.phase_response import PhaseResponse

from .controlled import AMPLITUDE_UNITS, MEAN_V, SPIKES, ZimetPlant
from .neurons import Cycle, cycle
from .pairs import PairRun, run_pair
from .params import OMEGA, Z_D
from .population import Population, PopulationConfig, order_parameter, phases, reduced_cycle


def sinusoidal(z_d: float = Z_D, omega: float = OMEGA) -> PhaseResponse:
    """Z = Z_d sin(theta) (Eq. 12)."""
    return PhaseResponse(2.0 * np.pi / omega, 0.0, np.zeros(1), np.array([z_d]))


def sniper(z_d: float = Z_D, omega: float = OMEGA) -> PhaseResponse:
    """Z = Z_d (1 - cos(theta)) (Eq. 13)."""
    return PhaseResponse(2.0 * np.pi / omega, z_d, np.array([-z_d]), np.zeros(1))


__all__ = [
    "AMPLITUDE_UNITS",
    "Cycle",
    "MEAN_V",
    "PairRun",
    "Population",
    "PopulationConfig",
    "SPIKES",
    "ZimetPlant",
    "cycle",
    "order_parameter",
    "phases",
    "reduced_cycle",
    "run_pair",
    "sinusoidal",
    "sniper",
]
