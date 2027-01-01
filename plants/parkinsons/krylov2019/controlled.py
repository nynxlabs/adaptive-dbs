"""The ensembles behind the shared `Plant` interface (`adapters.interface`).

The models are dimensionless, so **one second on the interface's clock is one unit of model time**.
One plant step is one pulse interval (Delta integration steps): a command sets the height A_n of the
pulse that starts with the step. Longer steps repeat the pulse.

C(t) is a sum over the pulses (II.C), so where one pulse runs into the next, we add them up. The end of the last pulse is
still delivered after stimulation is switched off.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from adapters.interface import (
    Observation, PlantCapabilities, Pulses, SignalSpec, StepResult, StimCommand, StimCommandError, StimLimits,
    StimState, whole_steps,
)

from .model import Ensemble, initial_state
from .params import BVDP, BVDP_RECT, EnsembleParams, PulseShape

SIGNAL_X = "mean_field_x"
SIGNAL_Y = "mean_field_y"


@dataclass(frozen=True)
class PlantConfig:
    ensemble: EnsembleParams = field(default_factory=lambda: BVDP)
    pulse: PulseShape = field(default_factory=lambda: BVDP_RECT)
    amplitude_limit: float = 1.0    # A_n within [-1, 1] (III.A)
    # Model time run without stimulation by every reset, before t = 0. The paper switches the
    # stimulation on at 1000 (BvdP) and 500 (HR) (III.B).
    spinup: float = 1000.0


class EnsemblePlant:
    """`reset(seed)` draws new currents and a new start. `restart()` keeps the currents and draws
    only a new start, for the next training episode."""

    def __init__(self, config: PlantConfig | None = None, seed: int = 0):
        self.config = c = config or PlantConfig()
        self.seed = seed
        self._wave = np.array(c.pulse.wave())
        dt, k = c.ensemble.dt, c.pulse.interval
        self._width_ms = 1000.0 * c.pulse.tau1 * dt
        self._spin_steps = whole_steps(c.spinup, dt) if c.spinup else 0
        if self._spin_steps is None:
            raise ValueError("the spin-up isn't a whole number of integration steps")
        self._caps = PlantCapabilities(
            stim=StimLimits(amplitude=(-c.amplitude_limit, c.amplitude_limit), amplitude_units="1", on_off=True),
            signals=(SignalSpec(SIGNAL_X, "1", 1.0 / dt, "mean of x_k, the field the controller sees"),
                     SignalSpec(SIGNAL_Y, "1", 1.0 / dt, "mean of y_k")),
            min_step_s=k * dt,
            initial_stim=StimState(frequency_hz=1.0 / (k * dt), amplitude=0.0, pulse_width_ms=self._width_ms, on=False),
        )
        self._specs = {s.name: s for s in self._caps.signals}
        self.reset()

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def _start(self) -> Observation:
        self.stim = self._caps.initial_stim
        self._steps = 0
        self._tail = np.zeros(0)        # what is left of earlier pulses, one value per step
        x, y = self.ensemble.advance(np.zeros(self._spin_steps))
        return Observation(-float(self.config.spinup), 0.0, {SIGNAL_X: x, SIGNAL_Y: y}, self._specs)

    def reset(self, seed: int | None = None) -> Observation:
        """The observation holds the unstimulated spin-up, from t = -spinup to 0."""
        if seed is not None:
            self.seed = seed
        self.ensemble = Ensemble(self.config.ensemble, self.seed)
        self._restarts = np.random.default_rng([self.seed, 1])
        return self._start()

    def restart(self, seed: int | None = None) -> Observation:
        """`seed` picks the start; without it, each call takes the next one of a stream set by the plant's seed."""
        rng = self._restarts if seed is None else np.random.default_rng([self.seed, 5, seed])
        self.ensemble.state = initial_state(self.config.ensemble, rng)
        return self._start()

    def _stimulation(self, a: float, pulses: int) -> np.ndarray:
        """C over `pulses` intervals, including what earlier pulses still deliver."""
        k, m = self.config.pulse.interval, len(self._wave)
        n = pulses * k
        c = np.zeros(max(n + m, len(self._tail)))
        c[:len(self._tail)] = self._tail
        if a:
            for i in range(0, n, k):
                c[i:i + m] += a * self._wave
        self._tail = c[n:]
        return c[:n]

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        problems = self._caps.stim.problems(command)
        if problems:
            raise StimCommandError("; ".join(problems))
        n = whole_steps(duration_s, self._caps.min_step_s)
        if n is None:
            raise ValueError(f"{duration_s} isn't a whole number of pulse intervals ({self._caps.min_step_s})")
        self.stim = self.stim.apply(command)
        a = self.stim.amplitude if self.stim.on else 0.0
        dt, k = self.config.ensemble.dt, self.config.pulse.interval
        first = self._steps
        x, y = self.ensemble.advance(self._stimulation(a, n))
        self._steps += n * k
        pulses = Pulses.empty()
        if a:
            pulses = Pulses((first + k * np.arange(n)) * dt, np.full(n, a), np.full(n, self._width_ms))
        obs = Observation(first * dt, self._steps * dt, {SIGNAL_X: x, SIGNAL_Y: y}, self._specs)
        return StepResult(obs, pulses, self.stim)
