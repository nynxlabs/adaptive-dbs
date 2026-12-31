"""The Wilson-Cowan model behind the shared `Plant` interface.

A pulse raises E by its amplitude at once (section 2.1: "an increase dE in the activity" of the VIM). It lands on
the state at the start of the integration step it falls in, before that step is taken. The model has no
pulse width, so the plant doesn't accept one. A controller that decides at every step (the paper's do) gets
exactly one pulse by switching on for one step. `pulse_in_update=True` adds the pulse in the Euler update instead, so that the
drift of that step doesn't see it yet: how the earlier paper describes its simulations (Duchet et al. 2020, section 5.1).
"""
from __future__ import annotations

import numpy as np

from adapters.interface import (
    Observation,
    PlantCapabilities,
    SignalSpec,
    StepResult,
    StimCommand,
    StimCommandError,
    StimLimits,
    StimState,
    whole_steps,
)
from adapters.pulses import PulseClock

from .model import advance, fixed_point
from .params import DT_S, HF_HZ, WCParams

UNITS = "activity"


class DuchetPlant:
    """`DuchetPlant(params, seed, max_amplitude=...)`. Records `E` (the tremor signal) and `I` at every step.

    `max_amplitude` (activity) is required: we didn't find a safety limit in the paper. A run starts at `start`,
    by default the fixed point (ours: we didn't find where the paper's runs start).
    """

    def __init__(self, params: WCParams, seed: int = 0, *, max_amplitude: float, start=None, dt_s: float = DT_S,
                 pulse_in_update: bool = False):
        self.params, self.seed, self.dt_s = params, seed, dt_s
        self.pulse_in_update = pulse_in_update
        self.start = np.array(fixed_point(params) if start is None else start, float)
        self._specs = {"E": SignalSpec("E", UNITS, 1.0 / dt_s, "VIM activity, the tremor signal"),
                       "I": SignalSpec("I", UNITS, 1.0 / dt_s, "nRT activity")}
        self._caps = PlantCapabilities(
            stim=StimLimits(frequency_hz=(0.0, 1.0 / dt_s), amplitude=(0.0, max_amplitude), amplitude_units=UNITS,
                            on_off=True),
            signals=tuple(self._specs.values()), min_step_s=dt_s,
            # the pulse width is a placeholder the interface needs; nothing reads it
            initial_stim=StimState(frequency_hz=HF_HZ, amplitude=0.0, pulse_width_ms=1000.0 * dt_s, on=False))
        self._clock = PulseClock()
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        self.seed = self.seed if seed is None else seed
        self._rng = np.random.default_rng(self.seed)
        self._x, self._n, self._stim = self.start.copy(), 0, self._caps.initial_stim
        self._clock.reset()
        return self._observe(0, np.empty((0, 2)))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, self.dt_s)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self.dt_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim, first = self._stim.apply(command), self._n
        pulses = self._clock.pulses(first * self.dt_s, (first + n) * self.dt_s, self._stim)
        kick = np.zeros(n)
        np.add.at(kick, np.clip(np.floor(pulses.times_s / self.dt_s + 1e-6).astype(int) - first, 0, n - 1), pulses.amplitude)
        out = np.empty((n, 2))
        for k in range(n):
            if not self.pulse_in_update:
                self._x[0] += kick[k]
            out[k] = advance(self.params, self._x, self.dt_s, self._rng)
            if self.pulse_in_update:
                out[k, 0] += kick[k]
            self._x = out[k].copy()
        self._n += n
        return StepResult(self._observe(first, out), pulses, self._stim)

    def _observe(self, first: int, x: np.ndarray) -> Observation:
        return Observation(first * self.dt_s, self._n * self.dt_s, {"E": x[:, 0].copy(), "I": x[:, 1].copy()}, self._specs)
