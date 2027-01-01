"""The Sermon 2024 model behind the shared `Plant` interface (adapters/README.md).

Signals, all at 10 kHz (one value per 0.1 ms, taken at the start of it):

- `erna`, "order": Re Z, the paper's stand-in for the recorded signal (§2.9);
- `erna_amplitude`, "order": |Z|, the paper's ERNA amplitude (0 to 1, no volts, §2.9);
- `second_order`, "order": |Z_2|, near 1 when the oscillators sit in one or two tight clusters (ours);
- `coupling`, "fraction": k_t / k_mu, which depletion lowers (Eq. 5);
- `dominant_fraction`, "fraction": oscillators within a quarter turn of the mean phase (ours, for S B.1);
- `phase_rate`, "Hz": the oscillators' mean phase advance (Eq. S.2), pulses included.

A controller sets frequency, amplitude and on/off. Amplitude is the paper's I_fact, relative to the
fitted stimulation (1 is about 3 mA, Fig. 5 caption); it scales both the pulse and the release
probabilities (Eq. 2, 11). The paper calls that valid only near 1 and uses 0.8 to 1.1, so that's the
default range; `amplitude_range` widens it. Frequencies span the paper's, 3 to 180 Hz.

A pulse train starts with a pulse when stimulation is switched on or its frequency changes.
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

from .model import RECORDED, Network, pulse_steps
from .params import DT_S, SETS, Params

ERNA, AMPLITUDE, SECOND, COUPLING, DOMINANT, PHASE_RATE = (
    "erna", "erna_amplitude", "second_order", "coupling", "dominant_fraction", "phase_rate")
SIGNALS = dict(zip((ERNA, AMPLITUDE, SECOND, COUPLING, DOMINANT, PHASE_RATE), RECORDED, strict=True))
UNITS = {ERNA: "order", AMPLITUDE: "order", SECOND: "order", COUPLING: "fraction", DOMINANT: "fraction",
         PHASE_RATE: "Hz"}
RATE_HZ = round(1 / DT_S)
MIN_STEP_S = 1e-3
DEFAULTS = {"params": "fitted", "overrides": {}, "dt_s": DT_S, "norm": "mean", "prc": "sine",
            "depletion": True, "amplitude_range": (0.8, 1.1)}


class SermonPlant:
    """`SermonPlant({"params": "fitted", ...}, seed)`; keys are `DEFAULTS`. `params` names a printed set
    (`params.SETS`) and `overrides` changes single constants of it. The seed sets the natural
    frequencies, the starting phases and the noise."""

    def __init__(self, config: dict[str, Any] | None = None, seed: int = 0):
        config = config or {}
        if unknown := set(config) - set(DEFAULTS):
            raise ValueError(f"unknown config keys {sorted(unknown)}")
        self.config = c = {**DEFAULTS, **config}
        self.params: Params = SETS[c["params"]].with_(**c["overrides"])
        self.seed = seed
        lo, hi = c["amplitude_range"]
        self._caps = PlantCapabilities(
            stim=StimLimits(frequency_hz=(3.0, 180.0), amplitude=(lo, hi),
                            amplitude_units="x fitted", on_off=True),
            signals=tuple(SignalSpec(n, UNITS[n], RATE_HZ) for n in SIGNALS),
            min_step_s=MIN_STEP_S,
            initial_stim=StimState(130.0, 1.0, DT_S * 1000, False))
        self._specs = {s.name: s for s in self._caps.signals}
        self.reset()

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        c = self.config
        self.net = Network(self.params, self.seed, dt_s=c["dt_s"], norm=c["norm"], prc=c["prc"],
                           depletion=c["depletion"])
        self._stim = self._caps.initial_stim
        self._k = 0                  # 0.1 ms steps since the reset
        self._onset: int | None = None
        return Observation(0.0, 0.0, {n: np.zeros(0) for n in SIGNALS}, self._specs)

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        blocks = whole_steps(duration_s, MIN_STEP_S)
        if blocks is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {MIN_STEP_S} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        old, self._stim = self._stim, self._stim.apply(command)
        stim, n = self._stim, blocks * round(MIN_STEP_S / DT_S)
        if not stim.on:
            self._onset = None
        elif self._onset is None or stim.frequency_hz != old.frequency_hz:
            self._onset = self._k
        at = np.zeros(0, dtype=int)
        if stim.delivering:
            at = pulse_steps(self._k - self._onset, n, stim.frequency_hz)
        drive = np.zeros(n)
        drive[at] = stim.amplitude
        out = self.net.run(drive)
        t0, self._k = self._k, self._k + n
        obs = Observation(t0 * DT_S, self._k * DT_S,
                          {name: out[:, j] for j, name in enumerate(SIGNALS)}, self._specs)
        pulses = Pulses((t0 + at) * DT_S, np.full(len(at), stim.amplitude), np.full(len(at), stim.pulse_width_ms))
        return StepResult(obs, pulses, stim)
