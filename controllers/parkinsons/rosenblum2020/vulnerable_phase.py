"""Suppress a collective rhythm with pulses at its vulnerable phase (Rosenblum 2020, Sections II-IV).

It reads one signal. `PhaseDevice` turns it into a phase and an amplitude a(t). When the phase is within `tolerance` of
`theta0` it fires a pulse of strength max(eps a, -a_max), and within `tolerance` of theta0 + pi one of the opposite
sign (Eqs. 6-7; eps <= 0 is the feedback strength). With `adapt`, both are tuned once per cycle (Eqs. 8-9):

    theta0 += k1 m (1 + tanh(k2 (m - a_stop)))        eps -= k3 m / cosh(k4 eps)

m is the cycle's mean of a(t) outside the two windows. The first rule turns theta0 only while the rhythm is stronger
than `a_stop`, a set fraction of its mean amplitude just before the stimulation starts.

Nothing here knows the plant. The settings the paper gives are for its own two ensembles, so none is a default.
We haven't built the rules for strengthening a rhythm (Section V).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

from .phase import PhaseDevice


@dataclass(frozen=True)
class Adaptation:
    """k1 in rad per signal unit, k2 in 1/signal unit, k3 in feedback strength per signal unit, k4 in 1/feedback
    strength. The mean before stimulation is taken over the last `baseline_s` seconds before `start_s`."""

    k1: float
    k2: float
    k3: float
    k4: float
    stop_fraction: float
    baseline_s: float


@dataclass(frozen=True)
class VulnerablePhaseConfig:
    omega0: float  # rad/s
    alpha: float  # 1/s
    mu: float  # s
    theta0: float  # rad; the starting value with `adapt`
    eps: float  # amplitude units per signal unit, <= 0; the starting value with `adapt`
    tolerance: float  # rad
    a_max: float  # A0, amplitude units
    start_s: float  # no pulses before this time
    adapt: Adaptation | None = None
    both_sides: bool = True  # False: only at theta0, once per cycle

    def __post_init__(self) -> None:
        if not 0 < self.tolerance < math.pi / 2:
            raise ValueError("tolerance must be between 0 and pi/2")
        if self.eps > 0 or not self.a_max > 0:
            raise ValueError("eps must be <= 0 and a_max positive")
        if self.adapt and not 0 < self.adapt.baseline_s <= self.start_s:
            raise ValueError("baseline_s must be positive and fit before start_s")


def _wrap(angle: float) -> float:
    return math.remainder(angle, 2.0 * math.pi)


class VulnerablePhaseController:
    """`shape` is one stimulus, a multiple of its strength per control period, any pause after it included
    (`pulses.rectangular`, `pulses.charge_balanced`). No new stimulus starts before the last one has played out.

    After a run: `fired` holds (time, side, strength), side +1 at theta0 and -1 opposite; `updates` holds
    (time, theta0, eps, mean amplitude) for every adaptation step. theta0 isn't wrapped."""

    def __init__(self, config: VulnerablePhaseConfig, shape: np.ndarray, *, signal: SignalNeed, amplitude_units: str,
                 control_period_s: float):
        self.config, self.signal = config, signal
        self.shape = [float(v) for v in shape]
        if not self.shape or max(abs(v) for v in self.shape) > 1.0:
            raise ValueError("shape must be non-empty and within [-1, 1]")
        self._device = PhaseDevice(config.omega0, config.alpha, config.mu, control_period_s)
        self.needs = ControllerNeeds(
            signals=(signal,), stim_params=frozenset({StimParam.AMPLITUDE, StimParam.ON}),
            control_period_s=control_period_s, stim_ranges={StimParam.AMPLITUDE: (-config.a_max, config.a_max)},
            amplitude_units=amplitude_units)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self._device.reset()
        self.theta0, self.eps = self.config.theta0, self.config.eps
        self.a_stop: float | None = None
        self.fired: list[tuple[float, int, float]] = []
        self.updates: list[tuple[float, float, float, float]] = []
        self._play, self._strength = len(self.shape), 0.0
        self._turned, self._last_phase = 0.0, 0.0
        self._sum, self._count = 0.0, 0
        self._base_sum, self._base_count = 0.0, 0

    def act(self, observation: Observation) -> StimCommand:
        samples = observation.values[self.signal.name]
        if len(samples) != 1:
            raise ValueError(f"needs exactly one sample per control period, got {len(samples)}")
        self._device.update(float(samples[0]))
        t, c = observation.t_end_s, self.config
        phase, a = self._device.phase, self._device.amplitude
        started = t >= c.start_s - 1e-9
        if not started:
            if c.adapt and t >= c.start_s - c.adapt.baseline_s - 1e-9:
                self._base_sum, self._base_count = self._base_sum + a, self._base_count + 1
            self._last_phase = phase
            return StimCommand(amplitude=0.0, on=False)
        if c.adapt:
            if self.a_stop is None:
                self.a_stop = c.adapt.stop_fraction * self._base_sum / self._base_count
            self._tune(t, phase, a)
        side = self._side(phase)
        if self._play >= len(self.shape) and (side == 1 or (side == -1 and c.both_sides)):
            self._play, self._strength = 0, side * max(self.eps * a, -c.a_max)
            self.fired.append((t, side, self._strength))
        value = 0.0
        if self._play < len(self.shape):
            value = self._strength * self.shape[self._play]
            self._play += 1
        return StimCommand(amplitude=value, on=value != 0.0)

    def _side(self, phase: float) -> int:
        """+1 near theta0, -1 near theta0 + pi, 0 elsewhere (Eq. 6)."""
        d = abs(_wrap(phase - self.theta0))
        return 1 if d < self.config.tolerance else -1 if math.pi - d < self.config.tolerance else 0

    def _tune(self, t: float, phase: float, a: float) -> None:
        k = self.config.adapt
        self._turned += _wrap(phase - self._last_phase)
        self._last_phase = phase
        if self._side(phase) == 0:
            self._sum, self._count = self._sum + a, self._count + 1
        if self._turned < 2.0 * math.pi:
            return
        self._turned -= 2.0 * math.pi
        if self._count:
            m = self._sum / self._count
            self.theta0 += k.k1 * m * (1.0 + math.tanh(k.k2 * (m - self.a_stop)))
            self.eps -= k.k3 * m / math.cosh(k.k4 * self.eps)
            self.updates.append((t, self.theta0, self.eps, m))
        self._sum, self._count = 0.0, 0
