"""The network with a four-site smooth stimulator on board, behind the shared `Plant` interface.

The interface carries one amplitude per step, and four sites with their own smooth, sample-by-sample
signals don't fit in it. So the feedback law runs inside the plant, as a device would, and a command
sets its gain: `amplitude` is the paper's K (dimensionless), `on` switches it. The law is handed in
(anything with `sites`, `update(x)` and `reset()`), so no controller code is imported here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from adapters.interface import (
    Observation, PlantCapabilities, Pulses, SignalSpec, StepResult, StimCommand, StimCommandError, StimLimits,
    StimState, whole_steps,
)
from plants.parkinsons.popovych2019 import Network, NetworkParams, Numerics
from plants.parkinsons.popovych2019.controlled import LFP, X


class SiteLaw(Protocol):
    sites: int

    def reset(self) -> None: ...

    def update(self, x: float) -> np.ndarray: ...


@dataclass(frozen=True)
class MultisiteConfig:
    network: NetworkParams = field(default_factory=NetworkParams)
    numerics: Numerics = field(default_factory=Numerics)
    gain_limit: float = 100.0         # a bound of ours; the text uses K up to 30
    step_s: float = 0.01              # shortest time between commands


class MultisitePlant:
    """STN cells are split into `law.sites` equal neighbouring groups; all cells of group i get
    Istim = K S_i(t) (section 2.3). S_i is refreshed at every LFP sample, 1/13 ms, and held in between
    (our choice). `amount` lists, per step, the mean of |K S_i| over time and sites."""

    def __init__(self, law: SiteLaw, config: MultisiteConfig | None = None, seed: int = 0,
                 spun_up: dict[int, tuple[np.ndarray, np.ndarray]] | None = None):
        self.config, self.law, self.seed = config or MultisiteConfig(), law, seed
        c, self._spun_up = self.config, dict(spun_up or {})
        if c.network.n % law.sites:
            raise ValueError("the STN cells don't divide evenly over the sites")
        self._each = c.network.n // law.sites
        rate = 1000.0 * c.numerics.steps_per_ms / c.numerics.record_every
        self._caps = PlantCapabilities(
            stim=StimLimits(amplitude=(-c.gain_limit, c.gain_limit), amplitude_units="1 (feedback gain K)", on_off=True),
            signals=(SignalSpec(X, "1", rate, "filtered LFP x = u' (Eq. 6)"),
                     SignalSpec(LFP, "1", rate, "raw LFP: mean synaptic variable of the STN cells")),
            min_step_s=c.step_s,
            initial_stim=StimState(frequency_hz=0.0, amplitude=0.0, pulse_width_ms=0.0, on=False),
        )
        self.reset()

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def _observe(self, t0_s: float, x: np.ndarray, lfp: np.ndarray) -> Observation:
        return Observation(t0_s, self.net.t_ms / 1000.0, {X: x, LFP: lfp}, {s.name: s for s in self._caps.signals})

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        self.net = Network(self.config.network, self.config.numerics, self.seed)
        if self.seed in self._spun_up:
            y, f = self._spun_up[self.seed]
            self.net.y[:], self.net.f[:] = y, f
        self.law.reset()
        self._s = self.law.update(float(self.net.f[1]))
        self.stim = self._caps.initial_stim
        self.amount: list[float] = []
        self._spikes: list[tuple[np.ndarray, np.ndarray]] = []
        return self._observe(0.0, np.zeros(0), np.zeros(0))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        problems = self._caps.stim.problems(command)
        if problems:
            raise StimCommandError("; ".join(problems))
        steps = whole_steps(duration_s, self._caps.min_step_s)
        if steps is None:
            raise ValueError(f"{duration_s} s isn't a whole number of {self._caps.min_step_s} s steps")
        self.stim = self.stim.apply(command)
        K = self.stim.amplitude if self.stim.on else 0.0
        t0 = self.net.t_ms / 1000.0
        every = self.config.numerics.record_every
        n = round(steps * self._caps.min_step_s * self._caps.signals[0].rate_hz)
        one, x, lfp, total = np.ones(every), np.empty(n), np.empty(n), 0.0
        for i in range(n):
            total += np.abs(self._s).sum()
            a, b, st, sc = self.net.advance(one, np.repeat(K * self._s, self._each))
            lfp[i], x[i] = a[0], b[0]
            if len(st):
                self._spikes.append((st, sc))
            self._s = self.law.update(x[i])
        self.amount.append(abs(K) * total / n / self.law.sites)
        return StepResult(self._observe(t0, x, lfp), Pulses.empty(), self.stim)

    def spikes(self) -> tuple[np.ndarray, np.ndarray]:
        """(times in ms, cells) since the reset; STN cells are 0..n-1, GPe cells n..2n-1."""
        if not self._spikes:
            return np.zeros(0), np.zeros(0, np.int64)
        return tuple(np.concatenate(a) for a in zip(*self._spikes))
