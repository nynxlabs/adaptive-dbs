"""Stimulation that switches on and off at set times (Sermon et al. 2024); see README.md."""
from .scheduled import ScheduledDBS, burst_windows

__all__ = ["ScheduledDBS", "burst_windows"]
