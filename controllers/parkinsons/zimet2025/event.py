"""Event-based stimulation: play one stored stimulus when the mean voltage crosses a threshold (Section 3.2).

The stimulus goes out as a staircase, one amplitude per control period, each the stimulus's mean over that
period, so the charge is exact. While a cycle plays, crossings are ignored.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam


def staircase(u: np.ndarray, duration_ms: float, hold_ms: float) -> np.ndarray:
    """Mean of u over each `hold_ms`; u is sampled evenly over [0, duration], linear in between, 0 afterwards."""
    t = np.linspace(0.0, duration_ms, len(u))
    area = np.concatenate([[0.0], np.cumsum(0.5 * (u[1:] + u[:-1]) * np.diff(t))])
    n = int(np.ceil(duration_ms / hold_ms - 1e-9))
    edges = np.minimum(np.arange(n + 1) * hold_ms, duration_ms)
    # the exact integral of the line through the samples, at any time
    i = np.clip(np.searchsorted(t, edges, side="right") - 1, 0, len(t) - 2)
    x = edges - t[i]
    slope = (u[i + 1] - u[i]) / (t[i + 1] - t[i])
    means = np.diff(area[i] + u[i] * x + 0.5 * slope * x**2) / hold_ms
    # a mean can't pass the stimulus's own extremes; rounding in the sums can, by about 1e-14
    return np.clip(means, min(0.0, u.min()), max(0.0, u.max()))


class EventTriggeredStimulus:
    """Plays `amplitudes`, one per control period, each time the signal triggers it.

    trigger="crossing": an upward crossing of the threshold, between two samples. trigger="above": any sample
    above it. Neither starts a cycle while one plays, with one exception for crossings: the staircase rounds the
    stimulus up to whole periods and starts up to one period after the crossing, so a neuron firing exactly one
    stimulus length later can cross while the last step is still due. That crossing counts, and the new cycle
    replaces the step. The threshold, the signal and the period are the caller's:
    the paper uses -30 mV on the mean voltage, and we read its trigger as "crossing". `started` counts the cycles.
    """

    def __init__(self, amplitudes: np.ndarray, *, signal: SignalNeed, threshold: float, amplitude_units: str,
                 control_period_s: float, trigger: Literal["crossing", "above"]):
        if trigger not in ("crossing", "above"):
            raise ValueError(f"unknown trigger {trigger!r}")
        self.amplitudes = np.asarray(amplitudes, dtype=float)
        if self.amplitudes.ndim != 1 or not len(self.amplitudes):
            raise ValueError("amplitudes must be a non-empty vector")
        self.signal, self.threshold, self.trigger = signal, float(threshold), trigger
        span = (min(0.0, float(self.amplitudes.min())), max(0.0, float(self.amplitudes.max())))
        self.needs = ControllerNeeds(signals=(signal,), stim_params=frozenset({StimParam.AMPLITUDE, StimParam.ON}),
                                     control_period_s=control_period_s, stim_ranges={StimParam.AMPLITUDE: span},
                                     amplitude_units=amplitude_units)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.started = 0
        self._next = len(self.amplitudes)  # nothing playing
        self._last: float | None = None

    def act(self, observation: Observation) -> StimCommand:
        fired = False
        for v in observation.values[self.signal.name]:
            above = v > self.threshold
            fired |= above if self.trigger == "above" else above and self._last is not None and self._last <= self.threshold
            self._last = float(v)
        spare = 1 if self.trigger == "crossing" else 0
        if self._next >= len(self.amplitudes) - spare and fired:
            self._next = 0
            self.started += 1
        if self._next >= len(self.amplitudes):
            return StimCommand(amplitude=0.0, on=False)
        self._next += 1
        return StimCommand(amplitude=float(self.amplitudes[self._next - 1]), on=True)
