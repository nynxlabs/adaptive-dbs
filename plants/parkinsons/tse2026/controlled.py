"""The rate model behind the shared `Plant` interface (`adapters.interface`).

**The stimulation is ours: the paper has none.** `amplitude` is a constant input added to one
population's I_p (Eq. 1), in that equation's own units (strength times rate), positive to excite, with
`on`. The model has no voltage or pulse, so there is no frequency or pulse width to set and `Pulses` stays
empty. Which population gets it and the accepted range are required: the paper gives neither.

The model has no noise. A seed only draws the starting rates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adapters.interface import (
    Observation, PlantCapabilities, Pulses, SignalSpec, StepResult, StimCommand, StimCommandError, StimLimits,
    StimState, whole_steps,
)

from .params import POPS, TARGET_HZ, RateParams
from .rate import DT_MS, RateModel

SIGNALS = {p: p.lower() + "_rate" for p in POPS}
SAMPLE_MS = 1.0


@dataclass(frozen=True)
class AddedInput:
    """Our stimulation input: which population it reaches and the largest size accepted either way."""

    target: str
    max_amplitude: float

    def __post_init__(self) -> None:
        if self.target not in POPS:
            raise ValueError(f"target must be one of {POPS}")
        if not self.max_amplitude > 0:
            raise ValueError("max_amplitude must be above 0")


def random_start(seed: int) -> np.ndarray:
    """Starting rates drawn uniformly within Table 1's target ranges (the paper prints no start)."""
    lo, hi = np.array([TARGET_HZ[p] for p in POPS]).T
    return np.random.default_rng(seed).uniform(lo, hi)


class Tse2026RatePlant:
    """Default parameters are Tables 1 and 2 with no delay, the paper's damping case; run here,
    its rates settle. `RateParams(delay_ms=16)` is the amplifying case, with a lasting rhythm."""

    def __init__(self, stim: AddedInput, params: RateParams | None = None, seed: int = 0):
        self.added, self.params, self.seed = stim, params or RateParams(), seed
        m = stim.max_amplitude
        self._caps = PlantCapabilities(
            stim=StimLimits(amplitude=(-m, m), amplitude_units="added I_p (Eq. 1)", on_off=True),
            signals=tuple(SignalSpec(s, "Hz", 1000.0 / SAMPLE_MS, f"firing rate of {p}") for p, s in SIGNALS.items()),
            min_step_s=SAMPLE_MS / 1000.0,
            initial_stim=StimState(frequency_hz=0.0, amplitude=0.0, pulse_width_ms=0.0, on=False),
        )
        self.reset()

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def _observe(self, t0_s: float, rates: np.ndarray) -> Observation:
        return Observation(t0_s, self.model.t_ms / 1000.0, {SIGNALS[p]: rates[:, i] for i, p in enumerate(POPS)},
                           {s.name: s for s in self._caps.signals})

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        self.model = RateModel(self.params, random_start(self.seed))
        self.stim = self._caps.initial_stim
        return self._observe(0.0, np.zeros((0, len(POPS))))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        problems = self._caps.stim.problems(command)
        if problems:
            raise StimCommandError("; ".join(problems))
        samples = whole_steps(duration_s, self._caps.min_step_s)
        if samples is None:
            raise ValueError(f"{duration_s} s isn't a whole number of {self._caps.min_step_s} s samples")
        self.stim = self.stim.apply(command)
        extra = np.zeros(len(POPS))
        if self.stim.on:
            extra[POPS.index(self.added.target)] = self.stim.amplitude
        t0 = self.model.t_ms / 1000.0
        rates = self.model.run(samples * SAMPLE_MS, extra)
        self.model.forget()
        every = round(SAMPLE_MS / DT_MS)
        return StepResult(self._observe(t0, rates[every - 1 :: every]), Pulses.empty(), self.stim)
