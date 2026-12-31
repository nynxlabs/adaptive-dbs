"""Event-triggered playback of a precomputed waveform (Moehlis, Zimet & Rajabi 2025, §IV).

When the average voltage goes above the threshold, one cycle of the waveform plays. Another starts only once it has
finished and the voltage crosses again.
"""
from __future__ import annotations

import math

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

THRESHOLD_MV = -30.0  # §IV


class EventTriggered:
    """Plays `waveform` (sampled at `t_ms`, uA/cm2) on each trigger, one value per control period.

    `rule`: "crossing" (an upward crossing between two readings, the paper's words) or "above" (any reading above the
    threshold while idle). The waveform lasts round(T / period) control periods, each held at the value at its start.
    """

    def __init__(self, t_ms: np.ndarray, waveform: np.ndarray, *, period_ms: float, threshold_mv: float = THRESHOLD_MV,
                 rule: str = "crossing"):
        if rule not in ("crossing", "above"):
            raise ValueError(f"unknown trigger rule {rule!r}")
        steps = round(float(t_ms[-1]) / period_ms)
        self.samples = np.interp(np.arange(steps) * period_ms, t_ms, waveform).tolist()
        self.threshold, self.rule = threshold_mv, rule
        peak = float(np.abs(self.samples).max())
        self._needs = ControllerNeeds(
            signals=(SignalNeed("mean_voltage", "mV"),),
            stim_params=frozenset({StimParam.AMPLITUDE}),
            control_period_s=period_ms / 1000.0,
            stim_ranges={StimParam.AMPLITUDE: (-peak, peak)},
            amplitude_units="uA/cm2",
        )
        self.reset(0)

    @property
    def needs(self) -> ControllerNeeds:
        return self._needs

    def reset(self, seed: int) -> None:
        self._last = math.inf       # no reading yet: the first one can't be a crossing
        self._next = len(self.samples)
        self.triggers = 0

    def act(self, observation: Observation) -> StimCommand:
        v = observation.latest("mean_voltage")
        idle = self._next >= len(self.samples)
        if v is not None:
            above = v > self.threshold
            if idle and above and (self.rule == "above" or self._last <= self.threshold):
                self._next, idle = 0, False
                self.triggers += 1
            self._last = v
        if idle:
            return StimCommand(amplitude=0.0)
        self._next += 1
        return StimCommand(amplitude=self.samples[self._next - 1])
