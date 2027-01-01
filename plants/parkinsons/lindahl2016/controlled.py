"""The network behind the shared `Plant` interface (`adapters.interface`).

The paper has no pulses and no electrode. Its only stimulation is a constant current into every cell of
one nucleus (Fig. 8C), which it compares with deep brain stimulation when the nucleus is the STN. So
`amplitude` is that current in pA, positive to excite and negative to inhibit, with `on`; there is no
frequency or pulse width to set, and `Pulses` stays empty.
"""
from __future__ import annotations

import numpy as np

from adapters.interface import (
    Observation, PlantCapabilities, Pulses, SignalSpec, StepResult, StimCommand, StimCommandError, StimLimits,
    StimState, whole_steps,
)

from .model import Network
from .params import POPS, PlantConfig

SIGNALS = {p: p.lower() + "_rate" for p in POPS}
MAX_PA = 1000.0         # our bound on commands: we didn't find a size in the paper


class Lindahl2016Plant:
    def __init__(self, config: PlantConfig | None = None, seed: int = 0):
        self.config = c = config or PlantConfig()
        if c.target not in POPS:
            raise ValueError(f"target must be one of {POPS}")
        self.seed = seed
        rate = 1000.0 / c.numerics.bin_ms
        self._caps = PlantCapabilities(
            stim=StimLimits(amplitude=(-MAX_PA, MAX_PA), amplitude_units="pA", on_off=True),
            signals=tuple(SignalSpec(s, "Hz", rate, f"mean firing rate of the {p} cells per bin") for p, s in SIGNALS.items()),
            min_step_s=c.numerics.bin_ms / 1000.0,
            initial_stim=StimState(frequency_hz=0.0, amplitude=0.0, pulse_width_ms=0.0, on=False),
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
        self.stim = self._caps.initial_stim
        self._spikes: list[tuple[np.ndarray, np.ndarray]] = []
        return self._observe(0.0, np.zeros((0, len(POPS))))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        problems = self._caps.stim.problems(command)
        if problems:
            raise StimCommandError("; ".join(problems))
        bins = whole_steps(duration_s, self._caps.min_step_s)
        if bins is None:
            raise ValueError(f"{duration_s} s isn't a whole number of {self._caps.min_step_s} s bins")
        self.stim = self.stim.apply(command)
        step0, num = self.net.step, self.config.numerics
        t, i = self.net.advance(bins * num.bin_ms, {self.config.target: self.stim.amplitude} if self.stim.on else None)
        self._spikes.append((t, i))
        # a spike at the end of a step belongs to the bin that holds the step
        b = (np.round(t / num.dt_ms).astype(np.int64) - 1 - step0) // num.steps_per_bin
        p = np.searchsorted(self.net.off, i, "right") - 1
        counts = np.bincount(b * len(POPS) + p, minlength=bins * len(POPS)).reshape(bins, len(POPS))
        return StepResult(self._observe(step0 * num.dt_ms / 1000.0, counts), Pulses.empty(), self.stim)

    def spikes(self) -> tuple[np.ndarray, np.ndarray]:
        """Every spike since the reset: (time in ms, cell number in the flat order of `POPS`)."""
        if not self._spikes:
            return np.zeros(0), np.zeros(0, np.int32)
        return tuple(np.concatenate([s[k] for s in self._spikes]) for k in (0, 1))
