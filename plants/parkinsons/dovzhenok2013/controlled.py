"""The network behind the shared `Plant` interface: pulse trains in, the electrodes' LFP out.

The paper stimulates only with its delayed-feedback waveform, a continuous current that
`adapters/dovzhenok2013_panels.py` runs step by step. The shared interface speaks in pulse trains, so pulses
are our extension: each one is a rectangle of `amplitude` (in the units of the plant's currents), sent through
every electrode and spread by the paper's weights. Ranges and starting settings are required, and so are the
cell and synapse parameters (`params.py`).

Signals: `stn_lfp_<cell>` for each electrode, the paper's X_j, which includes the stimulation
current itself. Each sample is one instant, not an average, so a short pulse shows up only when a sample lands on
it. There's no noise: the seed only sets the starting state.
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

from .electrodes import ElectrodeArray, Electrodes
from .model import Network
from .params import NetworkParams

UNITS = "model current"  # the unit of the currents in the parameter set


@dataclass(frozen=True)
class DBSDrive:
    """What a controller may set, and where it starts. Ours, not the paper's: every field is required."""

    limits: StimLimits
    initial: StimState


class DovzhenokPlant:
    def __init__(self, params: NetworkParams, electrodes: Electrodes, dbs: DBSDrive, seed: int = 0, *,
                 v0_range: tuple[float, float], dt_ms: float, rate_hz: float = 1000.0):
        self.params, self.electrodes, self.dbs, self.seed = params, electrodes, dbs, seed
        self._v0, self._dt = v0_range, dt_ms
        self._every = whole_steps(1000.0 / rate_hz, dt_ms)
        if self._every is None:
            raise ValueError(f"the sample period must be a whole number of {dt_ms} ms steps")
        self._array = ElectrodeArray([electrodes])
        self._specs = {f"stn_lfp_{s}": SignalSpec(f"stn_lfp_{s}", UNITS, rate_hz, f"X_j at STN cell {s}")
                       for s in electrodes.sites}
        self._caps = PlantCapabilities(stim=dbs.limits, signals=tuple(self._specs.values()),
                                       min_step_s=1.0 / rate_hz, initial_stim=dbs.initial)
        self._clock = PulseClock()
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        self.seed = self.seed if seed is None else seed
        self._net = Network(self.params, self.seed, v0_range=self._v0, dt_ms=self._dt)
        self._stim, self._n = self.dbs.initial, 0
        self._running: list[tuple[float, float, float]] = []  # pulses not over yet: start, end (ms), amplitude
        self._clock.reset()
        return self._observe(0, np.empty((0, len(self.electrodes.sites))))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, self._caps.min_step_s)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim, start = self._stim.apply(command), self._n
        period = self._caps.min_step_s
        pulses = self._clock.pulses(start * period, (start + n) * period, self._stim)
        drive = self._drive(pulses, n * self._every)
        out = np.empty((n, len(self.electrodes.sites)))
        for k in range(n):
            for i in range(k * self._every, (k + 1) * self._every):
                I = self._array.spread(np.full((1, self.electrodes.mask.size), drive[i]))
                self._net.step(I)
            out[k] = self._array.lfp(self._net.i_syn_stn(), I)[0, [s - 1 for s in self.electrodes.sites]]
        self._n += n
        return StepResult(self._observe(start, out), pulses, self._stim)

    def _drive(self, pulses: Pulses, steps: int) -> np.ndarray:
        """The electrodes' current in each integration step: its average over the step, so a pulse keeps its
        charge whatever the step. A pulse that outlasts this call goes on in the next one."""
        t0, dt = self._net.t_ms, self._dt
        self._running += [(1000.0 * t, 1000.0 * t + w, a)
                          for t, a, w in zip(pulses.times_s, pulses.amplitude, pulses.pulse_width_ms)]
        edges = t0 + dt * np.arange(steps + 1)
        drive = np.zeros(steps)
        for a, b, amp in self._running:
            drive += amp * np.clip(np.minimum(edges[1:], b) - np.maximum(edges[:-1], a), 0.0, None) / dt
        self._running = [p for p in self._running if p[1] > edges[-1]]
        return drive

    def _observe(self, start: int, x: np.ndarray) -> Observation:
        period = self._caps.min_step_s
        return Observation(start * period, self._n * period, {name: x[:, i].copy() for i, name in enumerate(self._specs)},
                           self._specs)
