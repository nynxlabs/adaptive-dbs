"""The globally coupled ensembles of Rosenblum 2020 (Chaos 30:093131), written from arXiv 2006.14355v2."""
from .controlled import MEAN_X, MEAN_Y, UNITS, RosenblumPlant
from .ensemble import Ensemble, EnsembleConfig

__all__ = ["MEAN_X", "MEAN_Y", "UNITS", "Ensemble", "EnsembleConfig", "RosenblumPlant"]
