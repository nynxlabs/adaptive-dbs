"""The Shi 2021 network behind the shared `Plant` interface (adapters/README.md).

**It accepts no stimulation**, because we found none in the paper: any command that sets a parameter is refused, and
no pulse is ever delivered. It can be run, recorded and scored like the other plants, but no controller that
sets stimulation can be paired with it.

Signals: `stn_rate`, `gpe_rate`, `gpi_rate`, "spikes/s", one value a step, and `stn_v`, `gpe_v`, `gpi_v`, "mV",
the population's mean voltage (the V(t) of 2.4.1), one sample every 0.1 ms. The synchrony measures need single
cells: `voltages()` and `spike_times()` give them.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from adapters.interface import (Observation, PlantCapabilities, Pulses, SignalSpec, StepResult, StimCommand,
                                StimCommandError, StimLimits, StimState, whole_steps)

from .model import Network
from .params import CELLS, DT, POPULATIONS, RECORD_MS

DEFAULTS = {"state": "parkinsonian", "i_str_gpe": 0.0, "g_min": None, "cortex_hz": None,
            "u_reading": "while_above", "step_ms": 100.0, "dt_ms": DT}


class ShiPlant:
    """`ShiPlant({"i_str_gpe": -8.0}, seed)`; keys are `DEFAULTS`. The seed draws wiring and starting voltages, so
    runs with the same seed and different inputs are paired."""

    def __init__(self, config: dict[str, Any] | None = None, seed: int = 0):
        config = dict(config or {})
        if unknown := set(config) - set(DEFAULTS):
            raise ValueError(f"unknown config keys {sorted(unknown)}")
        self.config = c = {**DEFAULTS, **config}
        if c["step_ms"] != int(c["step_ms"]) or c["step_ms"] < 1:
            raise ValueError("step_ms must be a whole number of ms")
        self.seed = seed
        self._network(seed)                              # refuse bad settings now, not at reset
        self._caps = PlantCapabilities(
            stim=StimLimits(),
            signals=(*(SignalSpec(f"{p}_rate", "spikes/s", 1000.0 / c["step_ms"], f"mean {p} firing rate over one step")
                       for p in POPULATIONS),
                     *(SignalSpec(f"{p}_v", "mV", 1000.0 / RECORD_MS, f"mean {p} membrane voltage") for p in POPULATIONS)),
            min_step_s=c["step_ms"] / 1000.0,
            initial_stim=StimState(0.0, 0.0, 0.0, False))
        self._specs = {s.name: s for s in self._caps.signals}

    def _network(self, seed: int) -> Network:
        c = self.config
        return Network(c["state"], np.random.default_rng(seed),
                       **{k: c[k] for k in ("i_str_gpe", "g_min", "cortex_hz", "u_reading", "dt_ms")})

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        self.net, self._n, self._out = self._network(self.seed), 0, []
        return self._observe(0, [])

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, self._caps.min_step_s)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        first = self._n
        new = [self.net.step(round(self.config["step_ms"] / self.net.dt)) for _ in range(n)]
        self._out += new
        self._n += n
        return StepResult(self._observe(first, new), Pulses.empty(), self._caps.initial_stim)

    def _observe(self, first: int, new: list[dict]) -> Observation:
        s = self._caps.min_step_s
        values = {}
        for q, p in enumerate(POPULATIONS):
            values[f"{p}_rate"] = np.array([len(o["spikes"][p][0]) / CELLS / s for o in new])
            values[f"{p}_v"] = np.concatenate([o["v"][q].mean(axis=0) for o in new]) if new else np.zeros(0)
        return Observation(first * s, self._n * s, values, self._specs)

    def voltages(self, population: str) -> np.ndarray:
        """Every sample since the reset, cells x time, mV. Sample j is at (j + 1) * 0.1 ms."""
        q = POPULATIONS.index(population)
        return np.concatenate([o["v"][q] for o in self._out], axis=1)

    def spike_times(self, population: str) -> list[np.ndarray]:
        """Spike times since the reset, ms, one array for each cell."""
        t, i = (np.concatenate([o["spikes"][population][j] for o in self._out]) for j in (0, 1))
        return [t[i == c] for c in range(CELLS)]
