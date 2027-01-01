"""The ensembles behind the shared `Plant` interface.

The models are dimensionless: one model time unit is reported as one second, so nothing here is a real frequency.
The command is the signed pulse strength P(t), held for one plant step (`hold_steps` integration steps). The controller
shapes its own pulses out of steps, and the plant reports every non-zero step as a pulse as wide as the step.
"""
from __future__ import annotations

import numpy as np

from adapters.interface import (
    Observation,
    PlantCapabilities,
    Pulses,
    SignalSpec,
    StepResult,
    StimCommand,
    StimCommandError,
    StimLimits,
    StimState,
    whole_steps,
)

from .ensemble import Ensemble, EnsembleConfig

MEAN_X, MEAN_Y = "mean_x", "mean_y"
UNITS = "1"


class RosenblumPlant:
    """`RosenblumPlant(config, seed, max_amplitude=...)`. The largest pulse is yours to give: in the paper it belongs
    to the controller (A0). `mean_x` is the signal the paper measures; `mean_y` is there for plots and checks."""

    def __init__(self, config: EnsembleConfig, seed: int = 0, *, max_amplitude: float, hold_steps: int = 1):
        if not 0 < max_amplitude < np.inf:
            raise ValueError("max_amplitude must be positive and finite")
        if hold_steps < 1:
            raise ValueError("hold_steps must be at least 1")
        self.config, self.seed, self._hold = config, seed, hold_steps
        period = config.dt * hold_steps
        self._specs = {MEAN_X: SignalSpec(MEAN_X, UNITS, 1.0 / period, "x averaged over the oscillators"),
                       MEAN_Y: SignalSpec(MEAN_Y, UNITS, 1.0 / period, "y averaged over the oscillators")}
        self._caps = PlantCapabilities(
            stim=StimLimits(amplitude=(-max_amplitude, max_amplitude), amplitude_units=UNITS, on_off=True),
            signals=tuple(self._specs.values()), min_step_s=period,
            initial_stim=StimState(frequency_hz=1.0 / period, amplitude=0.0, pulse_width_ms=1000.0 * period, on=False))
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        self.seed = self.seed if seed is None else seed
        self.ensemble = Ensemble(self.config, self.seed)
        self._stim, self._n = self._caps.initial_stim, 0
        return self._observe(0, self.ensemble.mean_field()[None, :])

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        k = whole_steps(duration_s, self._caps.min_step_s)
        if k is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim = self._stim.apply(command)
        pulse, start = self._stim.amplitude if self._stim.on else 0.0, self._n
        out = self.ensemble.advance(k * self._hold, pulse, every=self._hold)
        self._n += k
        pulses = Pulses.empty() if pulse == 0.0 else Pulses(
            (start + np.arange(k)) * self._caps.min_step_s, np.full(k, pulse), np.full(k, self._stim.pulse_width_ms))
        return StepResult(self._observe(start, out), pulses, self._stim)

    def _observe(self, start: int, out: np.ndarray) -> Observation:
        s = self._caps.min_step_s
        return Observation(start * s, self._n * s, {MEAN_X: out[:, 0].copy(), MEAN_Y: out[:, 1].copy()}, self._specs)
