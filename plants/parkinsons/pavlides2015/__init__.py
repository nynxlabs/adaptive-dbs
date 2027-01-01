"""Resonance and feedback models of parkinsonian beta (Pavlides, Hogan & Bogacz 2015). See README.md."""
from .controlled import DBSDrive, PavlidesPlant
from .model import POPULATIONS, RateNetwork, block, sigmoid, simulate
from .params import CAPTION_A, CAPTION_C, Params, feedback, resonance

__all__ = [
    "CAPTION_A",
    "CAPTION_C",
    "DBSDrive",
    "POPULATIONS",
    "Params",
    "PavlidesPlant",
    "RateNetwork",
    "block",
    "feedback",
    "resonance",
    "sigmoid",
    "simulate",
]
