"""Wilson-Cowan model of essential tremor (Duchet et al. 2021). Its fitted parameters come from an earlier paper: similar_work.py, README.md."""
from .controlled import DuchetPlant
from .model import drift, fixed_point, jacobian, simulate
from .params import WCParams

__all__ = ["DuchetPlant", "WCParams", "drift", "fixed_point", "jacobian", "simulate"]
