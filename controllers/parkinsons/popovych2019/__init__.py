"""On-off DBS and pulsatile linear delayed feedback (Popovych & Tass 2019). See README.md."""
from .delayed_feedback import LocalMaximumSwitch, PulsatileFeedback

__all__ = ["LocalMaximumSwitch", "PulsatileFeedback"]
