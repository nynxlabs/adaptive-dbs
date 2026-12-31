"""Weerasinghe et al. 2019: coupled oscillators for tremor, and their reduced response curves."""
from .controlled import WeerasinghePlant
from .model import Kuramoto
from .response import Fourier

__all__ = ["Fourier", "Kuramoto", "WeerasinghePlant"]
