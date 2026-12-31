"""Ortone et al. 2023: a spiking basal ganglia network with a striatal and a subthalamic beta loop. See README.md."""
from .model import Layout, Network, Record, full_model, simulate, two_loop_model
from .params import Readings

__all__ = ["Layout", "Network", "Readings", "Record", "full_model", "simulate", "two_loop_model"]
