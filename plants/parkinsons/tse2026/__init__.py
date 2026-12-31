"""Tse, Ermentrout & Rubin 2026: the rate model and the single cells. The spiking network isn't included."""
from .cells import fixed_points, lif_locked_t_in, spike_phases, time_to_spike
from .controlled import AddedInput, Tse2026RatePlant, random_start
from .params import EXAMPLES, POPS, TABLE3, Cell, Population, RateParams
from .rate import RateModel, oscillation

__all__ = ["AddedInput", "Cell", "EXAMPLES", "POPS", "Population", "RateModel", "RateParams", "TABLE3", "Tse2026RatePlant",
           "fixed_points", "lif_locked_t_in", "oscillation", "random_start", "spike_phases", "time_to_spike"]
