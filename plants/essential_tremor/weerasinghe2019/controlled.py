"""The full population behind the shared `Plant` interface (adapters/README.md).

What a controller reads, every time step: `activity` (the mean of cos theta, Eq. 1: the paper's stand-in for
the tremor signal, up to scale), `rho` and `psi_rad` (amplitude and phase of the order parameter, which the
paper equates with the tremor's Hilbert envelope and phase, Eq. 11). A real device would have to estimate
the last two; we didn't find in the paper how to do it live.

What it sets: pulse rate, intensity I and on/off. A pulse is one Euler step with X = 1, so its width is
fixed at one step and pulses start on whole steps. `INTENSITY_RANGE` and the pulse rates are our bounds, not the paper's.

`reset` settles the population for `settle_s` without stimulation; time 0 is after it. With no noise in the
main text's model, rho then only wanders by finite-size effects: this plant has no tremor bursts.
"""
from __future__ import annotations

from typing import Any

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

from .model import TWO_PI, Kuramoto
from .params import DT_S, INTENSITY
from .response import Fourier, coupling_for

INTENSITY_UNITS = "I (rad/s)"
INTENSITY_RANGE = (0.0, 1000.0)
SETTLE_S = 30.0


class WeerasinghePlant:
    """`WeerasinghePlant({"rho": 0.7, "z": Fourier(b=(-1.0,))}, seed)`.

    `z` (the oscillators' phase response) and one of `rho` (the unstimulated amplitude, which sets the coupling)
    or `k` are required: we found no patient's values in the paper. Other keys: `settle_s` and the keywords of
    `model.Kuramoto`.
    """

    def __init__(self, config: dict[str, Any], seed: int = 0):
        kw = dict(config)
        if kw.get("z") is None or (kw.get("rho") is None) == (kw.get("k") is None):
            raise ValueError("give `z` and either `rho` or `k`: we found no patient's values in the paper")
        z, rho, k = kw.pop("z"), kw.pop("rho", None), kw.pop("k", None)
        self.z = z if isinstance(z, Fourier) else Fourier(**{n: v if n == "a0" else tuple(v) for n, v in z.items()})
        self.k = float(coupling_for(rho, kw.get("gamma", 1.0)) if k is None else k)
        self.settle_s = float(kw.pop("settle_s", SETTLE_S))
        self.kw, self.seed = kw, seed
        self.dt = float(kw.get("dt", DT_S))
        rate = 1.0 / self.dt
        self._caps = PlantCapabilities(
            stim=StimLimits(frequency_hz=(0.1, rate), amplitude=INTENSITY_RANGE, amplitude_units=INTENSITY_UNITS,
                            on_off=True),
            signals=(SignalSpec("activity", "a.u.", rate, "mean of cos(theta), Eq. 1"),
                     SignalSpec("rho", "1", rate, "amplitude of the order parameter"),
                     SignalSpec("psi_rad", "rad", rate, "phase of the order parameter, 0 to 2 pi")),
            min_step_s=self.dt,
            initial_stim=StimState(rate, INTENSITY, 1000.0 * self.dt, False))
        self._specs = {s.name: s for s in self._caps.signals}
        self._clock = PulseClock()

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        self.net = Kuramoto(self.k, seed=self.seed, **self.kw)
        self.net.settle(self.settle_s)
        self._stim, self._n = self._caps.initial_stim, 0
        self._clock.reset()
        return self._observe(0, self.net.order)

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, self.dt)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self.dt} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim = s = self._stim.apply(command)
        start, r, pulsed = self._n, np.empty(n, complex), []
        for i in range(n):
            t = self._n * self.dt
            pulse = len(self._clock.pulses(t, t + self.dt, s)) > 0
            if pulse:
                pulsed.append(t)
            before = self.net.step(s.amplitude if pulse else 0.0, self.z)
            if i:
                r[i - 1] = before[0]
            self._n += 1
        r[-1] = self.net.order[0]
        pulses = Pulses(np.array(pulsed), np.full(len(pulsed), s.amplitude), np.full(len(pulsed), s.pulse_width_ms))
        return StepResult(self._observe(start, r), pulses, s)

    def _observe(self, start: int, r: np.ndarray) -> Observation:
        values = {"activity": r.real.copy(), "rho": np.abs(r), "psi_rad": np.mod(np.angle(r), TWO_PI)}
        return Observation(start * self.dt, self._n * self.dt, values, self._specs)
