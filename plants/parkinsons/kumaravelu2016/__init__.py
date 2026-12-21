"""Kumaravelu, Brocker & Grill (2016) cortex-basal ganglia-thalamus network, rebuilt from the
PMC author manuscript. See README.md in this folder."""
from .network import Plant, build
from .run import simulate

__all__ = ["Plant", "build", "simulate"]
