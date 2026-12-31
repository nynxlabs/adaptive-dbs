"""100 coupled, noisy neurons under one shared stimulus (§IV), behind the shared `Plant` interface.

    V_i' = fV(V_i, n_i) + alpha (mean(V) - V_i) + u(t) + eta_i(t)

The stimulus is a continuous waveform, not a pulse train: `amplitude` is u itself, signed, in uA/cm2 (C = 1, so it equals
mV/ms), held over each step. `Pulses` is therefore always empty; use the delivered `amplitude` for energy.
Euler-Maruyama. Two runs with the same seed get the same noise however the time is cut into steps.
"""
from __future__ import annotations

from dataclasses import astuple
from typing import Any

import numpy as np
from numba import njit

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

from .neuron import limit_cycle, rhs
from .params import SPIKE_MV, Neuron, Population

SIGNAL = "mean_voltage"
AMPLITUDE_UNITS = "uA/cm2"
MAX_AMPLITUDE = 100.0  # our bound on what a controller may ask for, not from the paper


@njit(cache=True)
def _advance(V, n, u, kick, dt, alpha, p, mean, spikes, k0):
    """Step V, n in place, one row of `kick` (mV) per step. Writes the mean voltage after each step, returns the spike count."""
    m = 0
    for s in range(kick.shape[0]):
        vbar = V.mean()
        total = 0.0
        for i in range(V.size):
            dV, dn = rhs(V[i], n[i], p)
            new = V[i] + dt * (dV + alpha * (vbar - V[i]) + u) + kick[s, i]
            if V[i] < SPIKE_MV <= new:
                spikes[m, 0], spikes[m, 1] = k0 + s + 1, i
                m += 1
            V[i] = new
            n[i] += dt * dn
            total += new
        mean[s] = total / V.size
    return m


class CoupledNeurons:
    """`CoupledNeurons({"dt_ms": 0.01}, seed)`; config keys are the fields of `params.Population`."""

    def __init__(self, config: dict[str, Any] | None = None, seed: int = 0, neuron: Neuron = Neuron()):
        self.params = Population(**(config or {}))
        if self.params.noise not in ("white", "per_step"):
            raise ValueError(f"unknown noise reading {self.params.noise!r}")
        self.neuron, self.seed = neuron, seed
        dt_s = self.params.dt_ms / 1000.0
        self._caps = PlantCapabilities(
            stim=StimLimits(amplitude=(-MAX_AMPLITUDE, MAX_AMPLITUDE), amplitude_units=AMPLITUDE_UNITS, on_off=True),
            signals=(SignalSpec(SIGNAL, "mV", 1.0 / dt_s, "average voltage of the population"),),
            min_step_s=dt_s,
            initial_stim=StimState(0.0, 0.0, 0.0, True),
        )
        self.reset()

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        p = self.params
        V0, n0 = limit_cycle(self.neuron).state(p.start_phase)
        self.V, self.n = np.full(p.n, V0), np.full(p.n, n0)
        self._rng = np.random.default_rng(self.seed)
        self._stim, self._k, self._spikes = self._caps.initial_stim, 0, []
        return self._observe(0, np.array([self.V.mean()]))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        steps = whole_steps(duration_s, self._caps.min_step_s)
        if steps is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim = self._stim.apply(command)
        p, start = self.params, self._k
        size = np.sqrt(2 * p.D * p.dt_ms) if p.noise == "white" else np.sqrt(2 * p.D) * p.dt_ms
        kick = size * self._rng.standard_normal((steps, p.n))
        u = self._stim.amplitude if self._stim.on else 0.0
        mean, spikes = np.empty(steps), np.empty((steps * p.n, 2), dtype=np.int64)
        m = _advance(self.V, self.n, u, kick, p.dt_ms, p.alpha, astuple(self.neuron), mean, spikes, start)
        if m:
            self._spikes.append(spikes[:m].copy())
        self._k += steps
        return StepResult(self._observe(start, mean), Pulses.empty(), self._stim)

    def spikes(self) -> tuple[np.ndarray, np.ndarray]:
        """(times in ms, neuron index) since the last reset."""
        s = np.concatenate(self._spikes) if self._spikes else np.empty((0, 2), dtype=np.int64)
        return s[:, 0] * self.params.dt_ms, s[:, 1]

    def _observe(self, start: int, mean: np.ndarray) -> Observation:
        dt = self._caps.min_step_s
        return Observation(start * dt, self._k * dt, {SIGNAL: mean}, {SIGNAL: self._caps.signals[0]})


def order_parameter(times_ms: np.ndarray, neuron: np.ndarray, n: int, at_ms: np.ndarray) -> np.ndarray:
    """|mean exp(i phase)| at each time; each neuron's phase runs 0 to 2 pi between its spikes (ours).

    Neurons without a spike on both sides of a time are left out there; NaN if fewer than half are left.
    """
    phase = np.full((n, len(at_ms)), np.nan)
    for i in range(n):
        t = times_ms[neuron == i]
        if len(t) > 1:
            phase[i] = 2 * np.pi * np.interp(at_ms, t, np.arange(len(t)), left=np.nan, right=np.nan)
    ok = np.isfinite(phase)
    count = ok.sum(axis=0)
    z = np.where(ok, np.exp(1j * np.where(ok, phase, 0.0)), 0).sum(axis=0)
    return np.where(count >= n / 2, np.abs(z) / np.maximum(count, 1), np.nan)
