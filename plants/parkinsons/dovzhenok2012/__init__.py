"""Tremor from the STN-GPe-feedback loop (Dovzhenok & Rubchinsky 2012). See README.md."""
from .controlled import AMPLITUDE_UNITS, DovzhenokPlant, STNCurrent
from .model import CELLS, Network, random_start, simulate, simulate_many, steady_gates
from .params import (
    NORMAL,
    PARKINSONIAN,
    Circuit,
    Strengths,
    dopamine,
    relay_circuit,
    without_feedback,
    without_stn_output,
)
from .snr import snr, spike_count, tremor_frequency

__all__ = [
    "AMPLITUDE_UNITS",
    "CELLS",
    "Circuit",
    "DovzhenokPlant",
    "NORMAL",
    "Network",
    "PARKINSONIAN",
    "STNCurrent",
    "Strengths",
    "dopamine",
    "random_start",
    "relay_circuit",
    "simulate",
    "simulate_many",
    "snr",
    "spike_count",
    "steady_gates",
    "tremor_frequency",
    "without_feedback",
    "without_stn_output",
]
