"""The Kumaravelu 2016 network behind the shared `Plant` interface, so any controller that fits
can run on it (adapters/README.md). One network per plant, on the CPU.

It wraps `network.Plant` and adds nothing to the model. What a controller reads:

- `gpi_beta_power`, (spikes/s)^2: the paper's band power (§2.7: 7-35 Hz) of the GPi
  spike spectrum (`analysis.population_spectrum`), over the last 1 s, every 0.1 s. The window, the
  step and the tapers are the paper's (§2.7). Reading it online, as a controller's
  input, is our testbed's choice: the paper computes it after the run.

What a controller sets: frequency, amplitude (uA/cm2), pulse width, on/off. `LIMITS` are testbed
bounds on what we let a controller ask for, not values from the paper. The stimulation starts off,
at 130 Hz and the paper's pulse (§2.6).

`reset` runs the 500 ms transient (our choice; the paper gives no value) and one full 1 s window without stimulation, so
the first observation already has a sample. Time 0 is after that.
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

from .analysis import band_power, population_spectrum
from .network import build
from .params import DBS

SIGNAL = "gpi_beta_power"
UNITS = "(spikes/s)^2"
STEP_MS, WINDOW_MS, TRANSIENT_MS = 100.0, 1000.0, 500.0
LIMITS = StimLimits(frequency_hz=(1.0, 250.0), amplitude=(0.0, 600.0), amplitude_units="uA/cm2",
                    pulse_width_ms=(0.05, 1.0), on_off=True)


class ControlledPlant:
    """`ControlledPlant({"state": "pd"}, seed)`; config keys are `params.DEFAULTS`."""

    def __init__(self, config: dict[str, Any] | None = None, seed: int = 0):
        self.config = dict(config or {})
        if self.config.get("n_networks", 1) != 1:
            raise ValueError("one controller drives one network: leave n_networks at 1")
        self.seed = seed
        self._caps = PlantCapabilities(
            stim=LIMITS,
            signals=(SignalSpec(SIGNAL, UNITS, 1000.0 / STEP_MS, "GPi 7-35 Hz band power, last 1 s"),),
            min_step_s=STEP_MS / 1000.0,
            initial_stim=StimState(130.0, float(DBS["amp"]), float(DBS["width_ms"]), False),
        )

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        self._net = build(self.config, self.seed)
        self._stim = self._caps.initial_stim
        warmup = TRANSIENT_MS + WINDOW_MS
        self._gpi = self._net.step(warmup)["spikes"]["gpi"]
        self._t0_ms = self._net.t_ms
        self._n = 0  # steps of STEP_MS since time 0
        return self._observe(0, [self._power()])

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, self._caps.min_step_s)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim = self._stim.apply(command)
        s, start = self._stim, self._n
        dbs = {"freq_hz": s.frequency_hz, "amp": s.amplitude, "width_ms": s.pulse_width_ms} if s.delivering else None
        power, pulses = [], []
        for _ in range(n):
            t0 = self._net.t_ms
            new = self._net.step(STEP_MS, {"dbs": dbs})["spikes"]["gpi"]
            pulses.append(self._pulses(t0, self._net.t_ms))
            keep = self._gpi["t"] >= self._net.t_ms - WINDOW_MS
            self._gpi = {k: np.concatenate([self._gpi[k][keep], new[k]]) for k in new}
            self._n += 1
            power.append(self._power())
        return StepResult(self._observe(start, power), Pulses.concat(pulses), s)

    # -- readouts

    def _power(self) -> float:
        t1 = self._net.t_ms
        f, psd = population_spectrum(self._gpi, 1, t1 - WINDOW_MS, t1)
        return float(band_power(f, psd)[0])

    def _observe(self, start: int, power: list[float]) -> Observation:
        dt = self._caps.min_step_s
        return Observation(start * dt, self._n * dt, {SIGNAL: np.array(power)}, {SIGNAL: self._caps.signals[0]})

    def _pulses(self, t0: float, t1: float) -> Pulses:
        """The onsets of the network's own pulse train in [t0, t1), on this plant's clock."""
        train = self._net.dbs
        period, origin = float(train.period[0]), float(train.origin[0])
        if not np.isfinite(period):
            return Pulses.empty()
        eps = 1e-6  # ms; far below the network's time step
        k = np.arange(np.ceil((t0 - origin - eps) / period), np.ceil((t1 - origin - eps) / period))
        t = (origin + k[k >= 0] * period - self._t0_ms) / 1000.0
        return Pulses(t, np.full(t.size, float(train.amp[0])), np.full(t.size, float(train.width[0])))
