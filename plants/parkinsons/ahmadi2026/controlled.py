"""The network behind the shared `Plant` interface.

A pulse is the paper's: a rectangular current in pA into every cell alike (Sec. 2.4). The paper uses 2 ms pulses of 50 to
250 pA, one per cycle at a chosen phase. We didn't find a rule in it for finding that phase while the network runs, so
there is no phase controller here; a controller times its own pulses by turning stimulation on and off.
Turning it off and on again starts a new pulse at once, so leave at least one pulse width between two: pulses closer than
that run together into one longer current.
"""
from __future__ import annotations

import numpy as np

from adapters.interface import (
    Observation,
    PlantCapabilities,
    SignalSpec,
    StepResult,
    StimCommand,
    StimCommandError,
    StimLimits,
    StimState,
    whole_steps,
)
from adapters.pulses import PulseClock

from . import params as p
from .analysis import counts
from .model import Network, Wiring
from .params import Readings

UNITS = "pA"
STEP_S = 0.001
SPECS = {s.name: s for s in (
    SignalSpec("activity", "% of cells", 1000.0, "spikes in each 1 ms, as a percentage of the 1,000 cells"),
    SignalSpec("excitatory_activity", "% of cells", 1000.0, "the same for the excitatory cells"),
    SignalSpec("inhibitory_activity", "% of cells", 1000.0, "the same for the inhibitory cells"),
)}


class AhmadiPlant:
    """`AhmadiPlant(wiring, limits, initial_stim, seed)`. `limits` are what a controller may ask for."""

    def __init__(self, wiring: Wiring, limits: StimLimits, initial_stim: StimState, seed: int = 0, *,
                 readings: Readings = Readings(), tau_in: float = p.TAU_IN, warmup_ms: int = p.TRANSIENT_MS):
        if limits.amplitude_units != UNITS:
            raise ValueError(f"amplitude is in {UNITS!r} units")
        if whole_steps(initial_stim.pulse_width_ms, p.DT_MS) is None:
            raise ValueError(f"the pulse width must be a whole number of {p.DT_MS} ms steps")
        self.wiring, self.readings, self.tau_in, self.warmup_ms, self.seed = wiring, readings, tau_in, warmup_ms, seed
        self._caps = PlantCapabilities(limits, tuple(SPECS.values()), STEP_S, initial_stim)
        self._clock = PulseClock()
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        """A fresh start after the paper's 1500 ms transient, without pulses. Time 0 is the end of the transient."""
        self.seed = self.seed if seed is None else seed
        self.network = Network(self.wiring, self.seed, readings=self.readings, tau_in=self.tau_in)
        self.network.advance(self.warmup_ms * p.STEPS_PER_MS)
        self._stim, self._ms, self._tail = self._caps.initial_stim, 0, np.zeros(0)
        self._clock.reset()
        return self._observe(0, np.zeros((0, 2), int))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n_ms = whole_steps(duration_s, STEP_S)
        if n_ms is None:
            raise ValueError(f"{duration_s} s is not a whole number of ms")
        problems = self._caps.stim.problems(command)
        if command.pulse_width_ms is not None and whole_steps(command.pulse_width_ms, p.DT_MS) is None:
            problems.append(f"the pulse width must be a whole number of {p.DT_MS} ms steps")
        stim = self._stim.apply(command)
        if stim.delivering and stim.frequency_hz * stim.pulse_width_ms > 1000.0:
            problems.append("pulses overlap")
        if problems:
            raise StimCommandError("; ".join(problems))
        self._stim, start, n = stim, self._ms, n_ms * p.STEPS_PER_MS
        self._ms += n_ms
        pulses = self._clock.pulses(start / 1000.0, self._ms / 1000.0, stim)
        width = round(stim.pulse_width_ms * p.STEPS_PER_MS)
        current = np.zeros(max(n, len(self._tail)) + width)
        current[: len(self._tail)] = self._tail  # a pulse still running from the step before
        for at in np.round((pulses.times_s * 1000.0 - start) * p.STEPS_PER_MS).astype(int):
            current[at: at + width] = stim.amplitude
        self._tail = np.trim_zeros(current[n:], "b")
        return StepResult(self._observe(start, self.network.advance(n, current[:n])), pulses, stim)

    def _observe(self, start_ms: int, spikes: np.ndarray) -> Observation:
        w, n_ms = self.wiring, self._ms - start_ms
        groups = {"activity": (0, w.n), "excitatory_activity": (0, w.n_e), "inhibitory_activity": (w.n_e, w.n)}
        values = {k: 100.0 * counts(spikes, n_ms, g) / (g[1] - g[0]) for k, g in groups.items()}
        return Observation(start_ms / 1000.0, self._ms / 1000.0, values, SPECS)
