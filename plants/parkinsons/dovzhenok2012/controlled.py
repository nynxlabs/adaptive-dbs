"""The tremor loop behind the shared `Plant` interface.

The paper has no stimulation: "We did not consider the effect of deep brain stimulation (DBS) on tremor in
the model" (Discussion). `STNCurrent` is our extension, with nothing filled in for you: rectangular pulses
of current into the STN neuron, whose sign, accepted ranges and starting settings are all required. One
neuron stands for a whole nucleus here, so a controller result on this plant is about that choice as much
as about the model.

The model has no noise. A seed only changes the starting state (`model.random_start`).
"""
from __future__ import annotations

from dataclasses import dataclass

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
from adapters.pulses import PulseClock

from .model import CELLS, DT_MS, VOLTAGES, Network, random_start
from .params import Circuit

AMPLITUDE_UNITS = "pA/um^2"


@dataclass(frozen=True)
class STNCurrent:
    """How stimulation reaches the STN. Ours, not the paper's: every field is required."""

    sign: int  # +1: a pulse depolarizes the STN neuron; -1: it hyperpolarizes it
    limits: StimLimits
    initial: StimState

    def __post_init__(self) -> None:
        if self.sign not in (1, -1):
            raise ValueError("sign must be +1 or -1")
        if self.limits.amplitude_units != AMPLITUDE_UNITS:
            raise ValueError(f"amplitude units must be {AMPLITUDE_UNITS}")


class DovzhenokPlant:
    """`DovzhenokPlant(circuit, dbs, seed)`: one circuit as a `Plant`, recording the three voltages."""

    def __init__(self, circuit: Circuit, dbs: STNCurrent, seed: int = 0, *, rate_hz: float = 10_000.0,
                 dt_ms: float = DT_MS):
        self.circuit, self.dbs, self.seed, self.dt_ms = circuit, dbs, seed, dt_ms
        self._every = whole_steps(1000.0 / rate_hz, dt_ms)
        if self._every is None:
            raise ValueError(f"the sample period must be a whole number of {dt_ms} ms steps")
        self._specs = {f"{c}_v": SignalSpec(f"{c}_v", "mV", rate_hz, f"{c} membrane potential") for c in CELLS}
        self._caps = PlantCapabilities(stim=dbs.limits, signals=tuple(self._specs.values()),
                                       min_step_s=1.0 / rate_hz, initial_stim=dbs.initial)
        self._clock = PulseClock()
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        self.seed = self.seed if seed is None else seed
        self._net = Network(self.circuit, random_start(self.circuit, self.seed), self.dt_ms)
        self._stim, self._n = self.dbs.initial, 0
        self._last: tuple[float, float, float] | None = None  # the last pulse: start (ms), width (ms), amplitude
        self._clock.reset()
        return self._observe(0, np.empty((0, len(CELLS))))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, self._caps.min_step_s)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim, start = self._stim.apply(command), self._n
        period = self._caps.min_step_s
        pulses = self._clock.pulses(start * period, (start + n) * period, self._stim)
        x = self._net.advance(n * self._every, every=self._every, stim=self._current(n * self._every, pulses))
        self._n += n
        return StepResult(self._observe(start, x[:, VOLTAGES]), pulses, self._stim)

    def _current(self, n: int, pulses: Pulses) -> np.ndarray | None:
        """Mean stimulation current over each integration step, so a pulse delivers its exact charge wherever its
        edges fall. A pulse running past the end of a step carries on in the next one; the newest pulse wins."""
        t0 = self._net.t_ms
        jobs = [] if self._last is None else [self._last]
        jobs += list(zip(1000.0 * pulses.times_s, pulses.pulse_width_ms, pulses.amplitude, strict=True))
        if jobs:
            self._last = tuple(map(float, jobs[-1]))
        out = np.zeros(n)
        for i, (t, width, amp) in enumerate(jobs):
            end = min(t + width, jobs[i + 1][0]) if i + 1 < len(jobs) else t + width
            a, b = (t - t0) / self.dt_ms, (end - t0) / self.dt_ms  # in steps
            lo, hi = max(0, int(np.floor(a))), min(n, int(np.ceil(b)))
            if hi > lo:
                k = np.arange(lo, hi)
                out[lo:hi] += amp * np.clip(np.minimum(b, k + 1) - np.maximum(a, k), 0.0, 1.0)
        return self.dbs.sign * out if out.any() else None

    def _observe(self, start: int, v: np.ndarray) -> Observation:
        period = self._caps.min_step_s
        return Observation(start * period, self._n * period,
                           {name: v[:, i].copy() for i, name in enumerate(self._specs)}, self._specs)
