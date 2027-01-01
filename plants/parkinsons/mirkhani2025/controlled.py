"""The Mirkhani 2025 network behind the shared `Plant` interface (adapters/README.md).

It wraps `KuramotoNetwork` with one lane and adds nothing to the model. What a controller reads,
once per 0.5 ms step:

- `beta_signal` (a.u.): Re r = rho cos(psi), the simulated recording (ours);
- `beta_phase` (rad, in (-pi, pi]): the mean phase psi, which the paper triggers on;
- `synchrony` (0 to 1): rho, proportional to the oscillation's amplitude (Eq. 3).

What it can set: on/off, pulse rate and pulse size. Pulses follow the shared `PulseClock`: turning
the stimulation on fires one at once, so a phase-triggered controller switches it on for one step
per pulse, and open-loop controllers work too. Pulse size is the largest phase shift of a single
oscillator, in rad. We found no size in the paper, so it starts at 0 and must be set by whoever
runs it. A pulse is an impulse within one step, so the pulse width is fixed.
The stimulation limits are ours.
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

from .model import KuramotoNetwork
from .params import Params, best_fits

SETTLE_S = 1.0   # ours: unrecorded time before t = 0


def rat(subject: str) -> Params:
    """The rat's printed parameter set with the smallest printed fitting error, e.g. "mc031"."""
    for f in best_fits():
        if f.subject == subject:
            return f.params()
    raise ValueError(f"unknown rat {subject!r}")


class ControlledPlant:
    """`ControlledPlant({"subject": "mc031"}, seed)`, or `{"params": Params(...)}`."""

    def __init__(self, config: dict[str, Any], seed: int = 0):
        cfg = dict(config)
        if set(cfg) not in ({"subject"}, {"params"}):
            raise ValueError("config takes exactly one of 'subject' or 'params'")
        self.params: Params = cfg["params"] if "params" in cfg else rat(cfg["subject"])
        self.config, self.seed = cfg, seed
        dt = self.params.dt
        rate = 1.0 / dt
        self._caps = PlantCapabilities(
            stim=StimLimits(frequency_hz=(0.0, rate), amplitude=(0.0, float(np.pi)),
                            amplitude_units="rad", on_off=True),
            signals=(SignalSpec("beta_signal", "a.u.", rate, "Re r = rho cos(psi)"),
                     SignalSpec("beta_phase", "rad", rate, "mean phase psi, wrapped to (-pi, pi]"),
                     SignalSpec("synchrony", "1", rate, "order parameter magnitude rho")),
            min_step_s=dt,
            initial_stim=StimState(130.0, 0.0, 1000.0 * dt, False),
        )
        self._specs = {s.name: s for s in self._caps.signals}
        self._clock = PulseClock()

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        self._net = KuramotoNetwork(self.params, self.seed)
        for _ in range(round(SETTLE_S / self.params.dt)):
            self._net.step()
        self._stim, self._n = self._caps.initial_stim, 0
        self._clock.reset()
        return self._observe(0, self._net.order.copy())

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        dt = self.params.dt
        n = whole_steps(duration_s, dt)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {dt} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim = self._stim.apply(command)
        start, r, pulses = self._n, np.empty(n, complex), []
        for k in range(n):
            t0 = self._n * dt
            p = self._clock.pulses(t0, t0 + dt, self._stim)
            pulses.append(p)
            r[k] = self._net.step(float(p.amplitude.sum()) if len(p) else None)[0]
            self._n += 1
        return StepResult(self._observe(start, r), Pulses.concat(pulses), self._stim)

    def _observe(self, start: int, r: np.ndarray) -> Observation:
        dt = self.params.dt
        values = {"beta_signal": r.real.copy(), "beta_phase": np.angle(r), "synchrony": np.abs(r)}
        return Observation(start * dt, self._n * dt, values, self._specs)
