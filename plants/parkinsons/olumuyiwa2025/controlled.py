"""The network behind the shared `Plant` interface, with the paper's forced spike-timing stimulation (III.C).

One step is one cycle: 5 s of pulses, then 1 s without, in which the firing rates are recorded. So each signal
gives one sample per 6 s, and a command holds for a whole cycle. Every pulse train starts at its cycle's start.

**Amplitudes are signed** (Fig. 2 caption): positive desynchronizes, negative reverses both pulse trains. A
negative amplitude is delivered here although `StimState.delivering` is false for it.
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

from . import params as p
from .analysis import mean_rate
from .model import Network, pulse_train, reach
from .params import Readings, Stimulation

CYCLE_S = p.ON_S + p.OFF_S
_ON, _OFF = (round(1000.0 * s / p.DT_MS) for s in (p.ON_S, p.OFF_S))
SPECS = {s.name: s for s in (
    SignalSpec("i_rate", "Hz", 1.0 / CYCLE_S, "mean firing rate of the inhibitory neurons in the 1 s without pulses"),
    SignalSpec("e_rate", "Hz", 1.0 / CYCLE_S, "the same for the excitatory neurons"),
    SignalSpec("ei_weight", "mV", 1.0 / CYCLE_S, "mean J_EI W_EI at the cycle's end; only a simulation has it"),
)}


class OlumuyiwaPlant:
    """`OlumuyiwaPlant(j_ei, stimulation, limits, seed)`. `limits` are the amplitude and frequency a controller may ask for."""

    def __init__(self, j_ei: float, stimulation: Stimulation, limits: StimLimits, seed: int = 0, *,
                 readings: Readings = Readings()):
        if limits.amplitude_units != "mV" or limits.pulse_width_ms is not None:
            raise ValueError("amplitude is in mV, and the paper keeps the pulse width at 2 ms")
        self.j_ei, self.stimulation, self.readings, self.seed = j_ei, stimulation, readings, seed
        self._reach = reach(stimulation)
        self._caps = PlantCapabilities(stim=limits, signals=tuple(SPECS.values()), min_step_s=CYCLE_S,
                                       initial_stim=StimState(0.0, 0.0, p.PULSE_WIDTH_MS, on=False))
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        self.seed = self.seed if seed is None else seed
        self.network = Network(self.j_ei, self.readings, self.seed, reach=self._reach)
        self._stim, self._cycle = self._caps.initial_stim, 0
        return self._observe(0, [])

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, CYCLE_S)
        if n is None:
            raise ValueError(f"{duration_s} s is not a whole number of {CYCLE_S} s cycles")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim, start = self._stim.apply(command), self._cycle
        rows, pulses = [], []
        for _ in range(n):
            drive, onsets = None, np.zeros(0, int)
            if self._stim.on and self._stim.amplitude != 0 and self._stim.frequency_hz > 0:
                drive, onsets = pulse_train(_ON, 0, self._stim.frequency_hz, self._stim.amplitude, self.stimulation.width_is)
            self.network.advance(_ON, drive)
            spikes, _ = self.network.advance(_OFF)
            rows.append((mean_rate(spikes, "I", _OFF), mean_rate(spikes, "E", _OFF), self.network.mean_weight_mv))
            times = self._cycle * CYCLE_S + onsets * p.DT_MS / 1000.0
            pulses.append(Pulses(times, np.full(len(times), float(self._stim.amplitude)),
                                 np.full(len(times), p.PULSE_WIDTH_MS)))
            self._cycle += 1
        return StepResult(self._observe(start, rows), Pulses.concat(pulses), self._stim)

    def _observe(self, start: int, rows: list) -> Observation:
        x = np.array(rows, dtype=float).reshape(-1, len(SPECS))
        return Observation(start * CYCLE_S, self._cycle * CYCLE_S, {k: x[:, i] for i, k in enumerate(SPECS)}, SPECS)
