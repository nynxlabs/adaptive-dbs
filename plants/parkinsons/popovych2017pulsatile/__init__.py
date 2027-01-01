"""The Popovych & Tass STN-GPe network as Popovych, Lysyansky, Rosenblum, Pikovsky & Tass (2017) stimulate it."""
from .controlled import FeedbackPlantConfig, NoisyNetwork, Popovych2017PulsatilePlant, stimulus_wave
from .params import FINE, NUMERICS, SMOOTH_HOLD_STEPS, STRONG, WEAK

__all__ = ["FINE", "FeedbackPlantConfig", "NUMERICS", "NoisyNetwork", "Popovych2017PulsatilePlant",
           "SMOOTH_HOLD_STEPS", "STRONG", "WEAK", "stimulus_wave"]
