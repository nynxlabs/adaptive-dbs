"""Delayed-feedback stimulation with a bounded current (Dovzhenok, Park, Worth & Rubchinsky 2013). See README.md."""
from .delayed_feedback import DampedOscillatorFilter, DelayedFeedback

__all__ = ["DampedOscillatorFilter", "DelayedFeedback"]
