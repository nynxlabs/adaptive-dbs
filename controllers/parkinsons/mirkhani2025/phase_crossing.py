"""Phase-locked stimulation: one pulse each time the tracked phase crosses a target phase.

Source: Mirkhani et al. 2025 (CC BY 4.0), Methods, "Full Kuramoto model": a pulse is delivered when
the mean phase crosses the target and more than 80% of a beta cycle has passed since the previous
pulse. licenses.yaml: `controller.mirkhani2025`.
"""
from __future__ import annotations

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

REFRACTORY_CYCLES = 0.8


def wrap(x):
    """Angle wrapped to [-pi, pi)."""
    return (np.asarray(x, float) + np.pi) % (2 * np.pi) - np.pi


def crossed(previous, current, target):
    """True where the phase moved forward through `target` between two samples (elementwise).

    The shorter way round is taken as the movement, and it has to be forward (ours)."""
    a, b = wrap(np.asarray(previous) - target), wrap(np.asarray(current) - target)
    return (a < 0) & (b >= 0) & (b - a < np.pi)


class PhaseTrigger:
    """The trigger rule for many recordings at once. `target`: one phase (rad) per recording.
    `cycle_s`: the length of a beta cycle, one value or one per recording."""

    def __init__(self, target, cycle_s, refractory_cycles: float = REFRACTORY_CYCLES):
        self.target = np.atleast_1d(np.asarray(target, float))
        self.wait_s = refractory_cycles * np.broadcast_to(np.asarray(cycle_s, float), self.target.shape)
        self.reset()

    def reset(self) -> None:
        self._previous: np.ndarray | None = None
        self._last = np.full(self.target.shape, -np.inf)

    def __call__(self, t_s: float, phase) -> np.ndarray:
        """Which recordings get a pulse now, given their phase at time `t_s`."""
        phase = np.atleast_1d(np.asarray(phase, float))
        if self._previous is None:
            fire = np.zeros(self.target.shape, bool)
        else:
            fire = crossed(self._previous, phase, self.target) & (t_s - self._last > self.wait_s)
        self._previous = phase.copy()
        self._last[fire] = t_s
        return fire


class PhaseLocked:
    """`PhaseTrigger` as a controller: switches stimulation on for one control period per pulse.

    `phase` is the signal it reads (rad); `amplitude` is the pulse size in the plant's units. We
    found no size in the paper, so it has no default. The control period should be the plant's shortest
    step, and every sample in it is checked. A pulse is a one-period burst at a frequency too low for
    a second pulse in it, so the wait between pulses must cover two periods."""

    def __init__(self, phase: SignalNeed, target_rad: float, *, cycle_s: float, amplitude: float,
                 control_period_s: float, amplitude_units: str | None = None):
        if REFRACTORY_CYCLES * cycle_s < 2 * control_period_s:
            raise ValueError("control_period_s must be at most half the wait between pulses")
        self.phase, self.amplitude = phase, amplitude
        self.frequency_hz = 1.0 / (2 * control_period_s)
        self.trigger = PhaseTrigger(target_rad, cycle_s)
        self.needs = ControllerNeeds(
            signals=(phase,), stim_params=frozenset({StimParam.ON, StimParam.AMPLITUDE, StimParam.FREQUENCY}),
            stim_ranges={StimParam.AMPLITUDE: (amplitude, amplitude),
                         StimParam.FREQUENCY: (self.frequency_hz, self.frequency_hz)},
            amplitude_units=amplitude_units,
            control_period_s=control_period_s)

    def reset(self, seed: int) -> None:
        self.trigger.reset()

    def act(self, observation: Observation) -> StimCommand:
        x = observation.values[self.phase.name]
        dt = (observation.t_end_s - observation.t_start_s) / max(len(x), 1)
        fire = [bool(self.trigger(observation.t_end_s - (len(x) - 1 - k) * dt, v)[0]) for k, v in enumerate(x)]
        return StimCommand(on=any(fire), amplitude=self.amplitude, frequency_hz=self.frequency_hz)
