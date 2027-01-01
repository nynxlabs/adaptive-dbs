"""The network behind the shared `Plant` interface (`adapters.interface`).

`amplitude` is the paper's stimulation intensity: the fraction of STN axons whose spikes are replaced
by the stimulator's pulses. The model has no current, pulse shape or pulse width: a pulse is one event
on each stimulated axon, and it reaches the pallidum after the STN's 2 ms delay. The cell bodies keep
firing, and the STN signal counts them (our choice).
"""
from __future__ import annotations

import numpy as np

from adapters.interface import (
    Observation, PlantCapabilities, Pulses, SignalSpec, StepResult, StimCommand, StimCommandError, StimLimits,
    StimState, whole_steps,
)

from .model import Network
from .params import POPS, PlantConfig

SIGNALS = {p: p.lower().replace("-", "_") + "_rate" for p in POPS}      # "GPe-TI" -> "gpe_ti_rate"
MAX_HZ = 250.0      # the range commands are checked against, a bound of ours: the paper uses 60-150 Hz


class Ahmadipour2026Plant:
    def __init__(self, config: PlantConfig | None = None, seed: int = 0):
        self.config = c = config or PlantConfig()
        self.seed = seed
        rate = 1000.0 / c.numerics.bin_ms
        self._caps = PlantCapabilities(
            stim=StimLimits(frequency_hz=(0.0, MAX_HZ), amplitude=(0.0, 1.0), amplitude_units="fraction of STN axons",
                            on_off=True),
            signals=tuple(SignalSpec(s, "Hz", rate, f"mean firing rate of the {p} cells per bin")
                          for p, s in SIGNALS.items()),
            min_step_s=c.numerics.bin_ms / 1000.0,
            # a pulse is one event, so its "width" is only the step it falls in
            initial_stim=StimState(frequency_hz=1000.0 / 7.0, amplitude=0.0, pulse_width_ms=c.numerics.dt_ms, on=False),
        )
        self.reset()

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def _observe(self, t0_s: float, counts: np.ndarray) -> Observation:
        hz = counts * (1000.0 / self.config.numerics.bin_ms) / self.net.sizes
        return Observation(t0_s, self.net.t_ms / 1000.0, {SIGNALS[p]: hz[:, i] for i, p in enumerate(POPS)},
                           {s.name: s for s in self._caps.signals})

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        self.net = Network(self.config.network, self.config.numerics, self.seed)
        self._pulse_rng = np.random.default_rng([self.seed, 1])
        self.stim = self._caps.initial_stim
        self._last_ms: float | None = None      # the last pulse, and the one due next
        self._next_ms = 0.0
        self._counts: list[np.ndarray] = []
        return self._observe(0.0, np.zeros((0, len(POPS)), np.int64))

    def _period(self) -> float:
        p = 1000.0 / self.stim.frequency_hz
        return p if self.config.pattern == "periodic" else self._pulse_rng.exponential(p)

    def _pulse_steps(self, n_steps: int) -> np.ndarray:
        """Which of the next steps carry a pulse; a pulse falls on the grid point at or before its time."""
        dt, first = self.config.numerics.dt_ms, self.net.step
        flags = np.zeros(n_steps, np.bool_)
        while True:
            i = int(np.floor(self._next_ms / dt + 1e-6)) - first
            if i >= n_steps:
                return flags
            flags[max(i, 0)] = True
            self._last_ms = self._next_ms
            self._next_ms += self._period()

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        problems = self._caps.stim.problems(command)
        if problems:
            raise StimCommandError("; ".join(problems))
        bins = whole_steps(duration_s, self._caps.min_step_s)
        if bins is None:
            raise ValueError(f"{duration_s} s isn't a whole number of {self._caps.min_step_s} s bins")
        before, self.stim = self.stim, self.stim.apply(command)
        now = self.net.t_ms
        dt, n = self.config.numerics.dt_ms, bins * self.config.numerics.steps_per_bin
        flags, rate = np.zeros(n, np.bool_), 0.0
        if self.stim.delivering:
            if self.config.pattern == "poisson-independent":
                rate = self.stim.frequency_hz / 1000.0
            else:
                if not before.delivering:                    # periodic trains start with a pulse at once
                    self._next_ms = now if self.config.pattern == "periodic" else now + self._period()
                elif before.frequency_hz != self.stim.frequency_hz:     # the new interval counts from the last pulse
                    last = now if self._last_ms is None else self._last_ms
                    self._next_ms = max(now, last + self._period())
                flags = self._pulse_steps(n)
        counts = self.net.advance(bins, flags, self.stim.amplitude if self.stim.delivering else 0.0, rate)
        self._counts.append(counts)
        at = now / 1000.0 + np.flatnonzero(flags) * dt / 1000.0
        pulses = Pulses(at, np.full(len(at), self.stim.amplitude), np.full(len(at), self.stim.pulse_width_ms))
        return StepResult(self._observe(now / 1000.0, counts), pulses, self.stim)

    def counts(self) -> dict[str, np.ndarray]:
        """The paper's activity since the reset: spikes per bin of each population."""
        c = np.concatenate(self._counts) if self._counts else np.zeros((0, len(POPS)), np.int64)
        return {p: c[:, i] for i, p in enumerate(POPS)}
