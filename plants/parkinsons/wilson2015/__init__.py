"""Neurons under regular pulses and noise, and their phase reduction (Wilson & Moehlis 2015): see README.md."""
from .neurons import Cycle, Snapshots, cycle, noise_curve, phase_of, population, pulse_curve, pulse_samples
from .params import HODGKIN_HUXLEY, THALAMIC, THALAMIC_FAST_R, Neuron
from .phase import (
    Curve,
    Locking,
    bin_centres,
    cluster_masses,
    clusters,
    curve_from_samples,
    density_before_pulse,
    lift,
    locking,
    lyapunov,
    settling,
    simulate,
    steady_state,
    stochastic_matrix,
    trough_shares,
    variance,
)

__all__ = ["HODGKIN_HUXLEY", "THALAMIC", "THALAMIC_FAST_R", "Curve", "Cycle", "Locking", "Neuron", "Snapshots", "bin_centres",
           "cluster_masses", "clusters", "curve_from_samples", "cycle", "density_before_pulse", "lift", "locking", "lyapunov",
           "noise_curve", "phase_of", "population", "pulse_curve", "pulse_samples", "settling", "simulate", "steady_state",
           "stochastic_matrix", "trough_shares", "variance"]
