"""Phase-locked sinusoidal stimulation during beta bursts (West et al. 2022). See README.md."""
from .phase_locked import BURST_S, PHASES_RAD, PhaseLocked, Playback, envelope_threshold, sense

__all__ = ["BURST_S", "PHASES_RAD", "PhaseLocked", "Playback", "envelope_threshold", "sense"]
