"""The resonance and feedback models behind the shared `Plant` interface.

The paper has no stimulation. `DBSDrive` is our extension, with nothing filled in for
you: a rate model has no single pulses, so a pulse train enters as its time average,

    u(t) = gain * amplitude * (frequency_hz * pulse_width_ms / 1000),

added to the STN's input inside F_S (the slot Join et al. 2026, Eq. 8, use for stimulation of the
related STN-GPe model). The gain (spk/s of STN input per unit of average amplitude), its sign, the
accepted ranges and the starting settings are all required. No value for them comes from this paper,
so a controller result on this plant is about the chosen drive as much as about the model.

The model has no noise (Eq. 1): runs with different seeds are identical, so seeds here are no
evidence of robustness.
"""
from __future__ import annotations

from dataclasses import dataclass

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

from .model import DT_MS, RateNetwork
from .params import Params

SIGNALS = ("stn_rate", "gpe_rate", "ctx_e_rate", "ctx_i_rate")  # S, G, E, I


@dataclass(frozen=True)
class DBSDrive:
    """How stimulation reaches the STN. Ours, not the paper's: every field is required."""

    gain: float  # spk/s of STN input per unit of time-averaged amplitude; negative inhibits
    limits: StimLimits
    initial: StimState

    def drive(self, stim: StimState) -> float:
        if not stim.delivering:
            return 0.0
        return self.gain * stim.amplitude * stim.frequency_hz * stim.pulse_width_ms / 1000.0


class PavlidesPlant:
    """`PavlidesPlant(params, dbs, seed)`: one model as a `Plant`, recording the four rates."""

    def __init__(self, params: Params, dbs: DBSDrive, seed: int = 0, *, history: float = 0.0,
                 rate_hz: float = 1000.0):
        self.params, self.dbs, self.seed, self.history = params, dbs, seed, history
        self._every = whole_steps(1000.0 / rate_hz, DT_MS)
        if self._every is None:
            raise ValueError(f"the sample period must be a whole number of {DT_MS} ms steps")
        self._specs = {n: SignalSpec(n, "Hz", rate_hz, f"mean {n.replace('_', ' ')}") for n in SIGNALS}
        self._caps = PlantCapabilities(stim=dbs.limits, signals=tuple(self._specs.values()),
                                       min_step_s=1.0 / rate_hz, initial_stim=dbs.initial)
        self._clock = PulseClock()
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        self.seed = self.seed if seed is None else seed
        self._net = RateNetwork(self.params, history=self.history)
        self._stim, self._n = self.dbs.initial, 0
        self._clock.reset()
        return self._observe(0, np.empty((0, 4)))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, self._caps.min_step_s)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim, start = self._stim.apply(command), self._n
        x = self._net.advance(n * self._every, u=self.dbs.drive(self._stim), every=self._every)[:, :, 0]
        self._n += n
        obs = self._observe(start, x)
        return StepResult(obs, self._clock.pulses(obs.t_start_s, obs.t_end_s, self._stim), self._stim)

    def _observe(self, start: int, x: np.ndarray) -> Observation:
        period = self._caps.min_step_s
        return Observation(start * period, self._n * period,
                           {name: x[:, i].copy() for i, name in enumerate(SIGNALS)}, self._specs)
