"""Either network behind the shared `Plant` interface. **The stimulation is ours: the paper has none.**

A pulse is a rectangular current added to the voltage equation of every STN cell alike, in the model's own current
units (the constant drive I_ext is 8). It says nothing about electrodes, axons or milliamps. The amplitude, rate and
pulse-width ranges have no default. The STN-only LFP stand-in is synaptic current, so a pulse shows in it only through
the cells; the loop's is the whole membrane current, so it also holds the pulse itself. A seed draws
the starting voltages; the network itself comes from `Wiring`.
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
from .model import Network, Wiring
from .params import Readings

UNITS = "model current"
STEP_S = 0.001
LFP_HZ = 4000.0
_STEP, _LFP = round(1.0 / p.DT_MS), round(p.STEPS_PER_S / LFP_HZ)
SPECS = {s.name: s for s in (
    SignalSpec("lfp", "model current", LFP_HZ, "the paper's LFP stand-in, averaged over each 0.25 ms; its size means nothing"),
    SignalSpec("stn_rate", "Hz", 1000.0, "mean STN firing rate in each 1 ms"),
)}


class SheheitliPlant:
    """`SheheitliPlant(wiring, c_bar, coupling, limits, initial_stim, seed)`. `limits` are what a controller may ask for.
    `warmup_s` is rounded to 0.1 s."""

    def __init__(self, wiring: Wiring, c_bar: float, coupling: float, limits: StimLimits, initial_stim: StimState,
                 seed: int = 0, *, readings: Readings = Readings(), delay_ms: float = p.LOOP_DELAY_MS,
                 warmup_s: float = p.TRANSIENT_S):
        if limits.amplitude_units != UNITS:
            raise ValueError(f"amplitude is in {UNITS!r} units")
        if whole_steps(initial_stim.pulse_width_ms, p.DT_MS) is None:
            raise ValueError(f"the pulse width must be a whole number of {p.DT_MS} ms steps")
        self.wiring, self.c_bar, self.coupling, self.seed = wiring, c_bar, coupling, seed
        self.readings, self.delay_ms, self.warmup_s = readings, delay_ms, warmup_s
        self._caps = PlantCapabilities(limits, tuple(SPECS.values()), STEP_S, initial_stim)
        self._clock = PulseClock()
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        """A fresh network after the paper's 3 s transient, without stimulation. Time 0 is the end of the transient."""
        self.seed = self.seed if seed is None else seed
        self.network = Network(self.wiring, self.c_bar, self.coupling, self.seed, readings=self.readings,
                               delay_ms=self.delay_ms)
        for _ in range(round(self.warmup_s * 10)):
            self.network.advance(p.STEPS_PER_S // 10)
        self._stim, self._ms, self._tail = self._caps.initial_stim, 0, np.zeros(0)
        self._clock.reset()
        return self._observe(0, np.zeros(0, int), np.zeros(0))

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
        spikes, lfp = self.network.advance(n, current[:n])
        stn = spikes[spikes[:, 1] < self.wiring.n_stn, 0]
        return StepResult(self._observe(start, np.bincount(stn // _STEP, minlength=n_ms), lfp), pulses, stim)

    def _observe(self, start_ms: int, count: np.ndarray, lfp: np.ndarray) -> Observation:
        values = {"lfp": lfp.reshape(-1, _LFP).mean(axis=1), "stn_rate": count * 1000.0 / self.wiring.n_stn}
        return Observation(start_ms / 1000.0, self._ms / 1000.0, values, SPECS)
