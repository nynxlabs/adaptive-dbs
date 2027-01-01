"""The two-circuit network behind the shared `Plant` interface.

The paper has no stimulation, so all of `DBSDrive` is ours and required. This is a rate model: a pulse train enters as its time average,

    u(t) = gain * amplitude * frequency_hz * pulse_width_ms / 1000,

added to every STN neuron's input in both circuits (model units). A result with it speaks for the drive as much as for the model.
The paper's rhythm is near 11 Hz, below beta, so a controller that reads a beta band (13-30 Hz) doesn't suit this circuit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adapters.interface import (
    Observation, PlantCapabilities, SignalSpec, StepResult, StimCommand, StimCommandError, StimLimits, StimState, whole_steps,
)
from adapters.pulses import PulseClock

from .model import Network
from .params import DT, POPULATIONS, RATE_PER_UNIT, Params

SIGNALS = tuple(f"{pop}{k}_rate" for pop in POPULATIONS for k in (1, 2))


@dataclass(frozen=True)
class DBSDrive:
    gain: float  # model units of STN input per unit of time-averaged amplitude; negative inhibits
    limits: StimLimits
    initial: StimState

    def input(self, stim: StimState) -> float:
        return self.gain * stim.amplitude * stim.frequency_hz * stim.pulse_width_ms / 1000.0 if stim.delivering else 0.0


class LebloisPlant:
    """`LebloisPlant(params, dbs, seed)`: population rates of both circuits at 1 kHz, over all neurons. Starts from silence."""

    def __init__(self, params: Params, dbs: DBSDrive, seed: int = 0):
        self.params, self.dbs, self.seed = params, dbs, seed
        self._every = whole_steps(1.0, DT)
        self._specs = {n: SignalSpec(n, "spk/s", 1000.0, "model activity times our 250 spk/s per unit") for n in SIGNALS}
        self._caps = PlantCapabilities(dbs.limits, tuple(self._specs.values()), 0.001, dbs.initial)
        self._clock = PulseClock()
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        self.seed = self.seed if seed is None else seed
        self._net, self._stim, self._n = Network(self.params, self.seed), self.dbs.initial, 0
        self._clock.reset()
        return self._observe(0, np.empty((0, len(SIGNALS))))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, 0.001)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of 0.001 s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim, start = self._stim.apply(command), self._n
        run = self._net.advance(n * self._every, stn=self.dbs.input(self._stim))
        self._n += n
        obs = self._observe(start, RATE_PER_UNIT * run.full[self._every - 1:: self._every].reshape(n, -1))
        return StepResult(obs, self._clock.pulses(obs.t_start_s, obs.t_end_s, self._stim), self._stim)

    def _observe(self, start: int, x: np.ndarray) -> Observation:
        return Observation(start / 1000, self._n / 1000, {n: x[:, i].copy() for i, n in enumerate(SIGNALS)}, self._specs)
