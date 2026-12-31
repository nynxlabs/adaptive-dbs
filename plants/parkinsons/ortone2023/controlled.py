"""The network behind the shared `Plant` interface. **The stimulation is ours: the paper has none.**

A pulse is a rectangular current in pA, added to I_e of every STN cell alike. It says nothing about electrodes, axons or
milliamps, so the ranges a controller may use have no default. Signals: mean firing rates in 1 ms bins, over the paper's
reference number of cells (section 1.8); the paper's beta measures are in `analysis.py`.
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

from . import params as p
from .model import Layout, Network
from .params import Readings

UNITS = "pA"
STEP_S = 0.001
_STEP = round(1.0 / p.DT_MS)


class OrtonePlant:
    """`OrtonePlant(full_model(dopamine=1.03), limits, initial_stim, seed)`. A seed draws the network, its start and its noise."""

    def __init__(self, layout: Layout, limits: StimLimits, initial_stim: StimState, seed: int = 0, *,
                 readings: Readings = Readings(), warmup_ms: int = p.WARMUP_MS):
        if limits.amplitude_units != UNITS:
            raise ValueError(f"amplitude is in {UNITS}")
        if whole_steps(initial_stim.pulse_width_ms, p.DT_MS) is None:
            raise ValueError(f"the pulse width must be a whole number of {p.DT_MS} ms steps")
        self.layout, self.readings, self.warmup_ms, self.seed = layout, readings, warmup_ms, seed
        self._names = [q.name for q in layout.populations]
        self._specs = {s.name: s for s in (SignalSpec(f"{k}_rate", "Hz", 1000.0, f"mean {k} firing rate in each 1 ms")
                                           for k in self._names)}
        self._caps = PlantCapabilities(limits, tuple(self._specs.values()), STEP_S, initial_stim)
        self._clock = PulseClock()
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        """A new network after the paper's 500 ms warm-up, without stimulation. Time 0 is the end of the warm-up."""
        self.seed = self.seed if seed is None else seed
        self.network = Network(self.layout, self.seed, readings=self.readings)
        self.network.advance(self.warmup_ms * _STEP)
        self._stim, self._ms, self._tail = self._caps.initial_stim, 0, np.zeros(0)
        self._clock.reset()
        return self._observe(0, np.zeros((len(self._names), 0)))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n_ms = whole_steps(duration_s, STEP_S)
        if n_ms is None:
            raise ValueError(f"{duration_s} s is not a whole number of ms")
        problems = self._caps.stim.problems(command)
        if command.pulse_width_ms is not None and whole_steps(command.pulse_width_ms, p.DT_MS) is None:
            problems.append(f"the pulse width must be a whole number of {p.DT_MS} ms steps")
        stim = self._stim.apply(command)
        if stim.delivering and stim.frequency_hz * stim.pulse_width_ms > 1000.0:
            problems.append("pulses overlap")
        if problems:
            raise StimCommandError("; ".join(problems))
        self._stim, start, n = stim, self._ms, n_ms * _STEP
        self._ms += n_ms
        pulses = self._clock.pulses(start / 1000.0, self._ms / 1000.0, stim)
        width = round(stim.pulse_width_ms / p.DT_MS)
        current = np.zeros(max(n, len(self._tail)) + width)
        current[: len(self._tail)] = self._tail  # a pulse still running from the step before
        for at in np.round((pulses.times_s * 1000.0 - start) / p.DT_MS).astype(int):
            current[at: at + width] = stim.amplitude
        self._tail = np.trim_zeros(current[n:], "b")
        _, recorded = self.network.advance(n, current[:n], "STN")
        return StepResult(self._observe(start, recorded.reshape(len(self._names), n_ms, _STEP).sum(axis=2)), pulses, stim)

    def _observe(self, start_ms: int, counts: np.ndarray) -> Observation:
        values = {f"{k}_rate": counts[i] * 1000.0 / self.layout.recorded(k) for i, k in enumerate(self._names)}
        return Observation(start_ms / 1000.0, self._ms / 1000.0, values, self._specs)
