"""The population behind the shared `Plant` interface.

The paper's stimulus is a waveform u(t) added to every neuron's dV/dt. Here it's a staircase: each command sets
the current (signed, uA/cm^2), held until the next one, and the plant reports every held step as a pulse as
wide as the step. So pulse rate and width are fixed by `hold_ms`, and energy sums to int u^2 dt.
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

from .population import Population, PopulationConfig

AMPLITUDE_UNITS = "uA/cm^2"
MEAN_V = "mean_v"
SPIKES = "spikes"


class ZimetPlant:
    """`ZimetPlant(config, seed, max_current=...)`. The paper's limit belongs to the stimulus, not to
    the neurons, so the largest current the plant accepts is yours to give."""

    population_type = Population  # a paper that shares these neurons can bring its own

    def __init__(self, config: PopulationConfig, seed: int = 0, *, max_current: float, hold_ms: float = 0.05):
        self._per_hold = whole_steps(hold_ms, config.dt_ms)
        if self._per_hold is None:
            raise ValueError(f"hold_ms must be a whole number of {config.dt_ms} ms steps")
        if not 0 < max_current < np.inf:
            raise ValueError("max_current must be positive and finite")
        self.config, self.seed, self.hold_ms = config, seed, hold_ms
        rate = 1000.0 / hold_ms
        self._specs = {MEAN_V: SignalSpec(MEAN_V, "mV", rate, "voltage averaged over the neurons"),
                       SPIKES: SignalSpec(SPIKES, "count", rate, "spikes of all neurons since the last sample")}
        self._caps = PlantCapabilities(
            stim=StimLimits(amplitude=(-max_current, max_current), amplitude_units=AMPLITUDE_UNITS, on_off=True),
            signals=tuple(self._specs.values()), min_step_s=hold_ms / 1000.0,
            initial_stim=StimState(frequency_hz=rate, amplitude=0.0, pulse_width_ms=hold_ms, on=False))
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        self.seed = self.seed if seed is None else seed
        self.population = self.population_type(self.config, self.seed)
        self._stim, self._n = self._caps.initial_stim, 0
        return self._observe(0, np.zeros((0, 2)))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        k = whole_steps(duration_s, self._caps.min_step_s)
        if k is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim = self._stim.apply(command)
        u, start = self._stim.amplitude if self._stim.on else 0.0, self._n
        out = np.empty((k, 2))
        for i in range(k):
            mean, spikes = self.population.advance(self._per_hold, u)
            out[i] = mean, spikes.sum()
        self._n += k
        pulses = Pulses.empty() if u == 0.0 else Pulses(
            (start + np.arange(k)) * self._caps.min_step_s, np.full(k, u), np.full(k, self.hold_ms))
        return StepResult(self._observe(start, out), pulses, self._stim)

    def _observe(self, start: int, x: np.ndarray) -> Observation:
        p = self._caps.min_step_s
        return Observation(start * p, self._n * p, {MEAN_V: x[:, 0].copy(), SPIKES: x[:, 1].copy()}, self._specs)
