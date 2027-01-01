"""Globally coupled Bonhoeffer-van der Pol and Hindmarsh-Rose ensembles (Krylov, Dylov & Rosenblum 2019)."""
from .controlled import SIGNAL_X, SIGNAL_Y, EnsemblePlant, PlantConfig
from .model import Ensemble
from .params import (
    BVDP, BVDP_BALANCED, BVDP_RECT, HR, HR_BALANCED, HR_RECT, EnsembleParams, PulseShape,
)

__all__ = ["BVDP", "BVDP_BALANCED", "BVDP_RECT", "HR", "HR_BALANCED", "HR_RECT", "SIGNAL_X", "SIGNAL_Y", "Ensemble",
           "EnsembleParams", "EnsemblePlant", "PlantConfig", "PulseShape"]
