"""Magnitude-constrained optimal chaotic desynchronization (Zimet, Rajabi & Moehlis 2025). See README.md."""
from .event import EventTriggeredStimulus, staircase
from .optimal import OptimalStimulus, optimal_stimulus

__all__ = ["EventTriggeredStimulus", "OptimalStimulus", "optimal_stimulus", "staircase"]
