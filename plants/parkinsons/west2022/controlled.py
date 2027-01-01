"""The West 2022 circuit behind the shared `Plant` interface (adapters/README.md).

What a controller reads: the output voltage of each of the six sources (`m2_v`, `str_v`, `gpe_v`,
`stn_v`, `gpi_v`, `thal_v`; the model's own units), sampled at 1 kHz (our choice: we
found no output rate).

What it sets: a sinusoid added to one population's input (Eq. 6-7), by frequency, amplitude, phase and
on/off. The amplitude is a fraction of that population's noise SD, C sigma, the paper's own unit, also when
`noise` gives that population none (the superficial layer, by default). The
phase holds from the start of the step it is sent with and runs on at the set frequency until the next
one. `LIMITS` are our own bounds, not paper values. There are no pulses, so `StepResult.pulses` is empty
and pulse-based metrics (rate, energy) read zero.

`reset` runs the paper's 3 s burn-in from zero (S2 Appendix); time 0 is after it.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from adapters.interface import (
    Observation,
    PlantCapabilities,
    Pulses,
    SignalSpec,
    SinusoidState,
    StepResult,
    StimCommand,
    StimCommandError,
    StimLimits,
    whole_steps,
)

from .model import CBGT
from .params import BURN_IN_S, SOURCE_POP, SOURCES, STATES

UNITS = "model units"
AMPLITUDE_UNITS = "intrinsic-noise SD"
OUT_MS = 1.0
LIMITS = StimLimits(frequency_hz=(1.0, 250.0), amplitude=(0.0, 10.0), amplitude_units=AMPLITUDE_UNITS,
                    on_off=True, phase_rad=(-2 * math.pi, 2 * math.pi))


class WestPlant:
    """`WestPlant({"R": ..., "sigma": ...}, seed)`.

    `R` and `sigma` are required: we found neither in the paper. Optional keys: `state` (a name in
    `params.STATES`) or `scale` ({(target, source): factor}), and the keywords of `model.CBGT`.
    """

    def __init__(self, config: dict[str, Any], seed: int = 0):
        kw = dict(config)
        missing = [k for k in ("R", "sigma") if kw.get(k) is None]
        if missing:
            raise ValueError(f"{' and '.join(missing)} must be given: we didn't find a value in the paper "
                             "(README.md, What we didn't find)")
        state = kw.pop("state", None)
        if state is not None:
            if kw.get("scale"):
                raise ValueError("give `state` or `scale`, not both")
            kw["scale"] = STATES[state]
        self.model = CBGT(seed=seed, out_ms=OUT_MS, **kw)
        self.seed = seed
        rate = 1000.0 / OUT_MS
        self._caps = PlantCapabilities(
            stim=LIMITS,
            signals=tuple(SignalSpec(f"{s}_v", UNITS, rate, f"{s} output voltage") for s in SOURCES),
            min_step_s=OUT_MS / 1000.0,
            initial_stim=SinusoidState(18.0, 0.0, 0.0, False, 0.0),
        )
        self._specs = {s.name: s for s in self._caps.signals}

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        self.model.reset(self.seed)
        v = self.model.run(round(BURN_IN_S * 1000 / OUT_MS))
        self._stim, self._n = self._caps.initial_stim, 0
        return self._observe(0, v[-1:])

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, self._caps.min_step_s)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        s = self._stim.apply(command)
        v = self.model.run(n, s.amplitude if s.delivering else 0.0, s.frequency_hz, s.phase_rad)
        start, self._n = self._n, self._n + n
        ran_on = math.remainder(s.phase_rad + 2 * math.pi * s.frequency_hz * duration_s, 2 * math.pi)
        self._stim = s.apply(StimCommand(phase_rad=ran_on))
        return StepResult(self._observe(start, v), Pulses.empty(), s)

    def _observe(self, start: int, v: np.ndarray) -> Observation:
        dt = self._caps.min_step_s
        return Observation(start * dt, self._n * dt,
                           {f"{s}_v": v[:, p].copy() for s, p in zip(SOURCES, SOURCE_POP)}, self._specs)
