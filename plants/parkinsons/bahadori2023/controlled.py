"""The Bahadori-Jahromi 2023 network behind the shared `Plant` interface (adapters/README.md).

Signals (one step is the paper's sampling interval, `ts_ms`, 50 ms by default, §2.5):

- `stn_beta_arv`, "lfp": one value a step, the mean of the rectified 15-30 Hz STN LFP over that
  step (§2.4, §2.5). The LFP is the mean synaptic variable, so ours has no volts. Eq. 19 divides
  the scale out as long as the target is measured the same way.
- `dbs_power`, "mA^2": one value a step, the mean square of the delivered current. The paper's
  energy index (Eq. 23) is the square root of its mean over a run.
- `stn_lfp`, `gpe_lfp`, `gpi_lfp`, "lfp", at 1 kHz.

A controller sets frequency, amplitude (mA) and on/off. Spikes stay on the plant
(`spikes`, times in ms on this plant's clock) for the measures in `adapters/bahadori2023_panels.py`.

What we didn't find here, or chose ourselves:

- `dbs_scale`: pA/um^2 of membrane current per mA. No default: stimulating without it is
  an error.
- `pulse`: "width" (default) is a rectangular pulse of delta = 5 ms every period; "equation" builds
  it from Eq. 18's sines; "biphasic" is Eq. 25, cut off where the next pulse starts.
- A pulse keeps the amplitude it started with, even across a control step.
- The band-pass runs forward in time only (Butterworth, `filter_order` 2 per edge), since a loop
  can't filter with samples it hasn't seen. We didn't find the settings of the paper's filter.
- `transient_ms` (1000) runs without stimulation before time 0.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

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

from .model import DT_MS, Network
from .params import BETA_BAND_HZ, BIPHASIC, DBS, TS_MS, Gaps

ARV, POWER = "stn_beta_arv", "dbs_power"
LFPS = ("stn_lfp", "gpe_lfp", "gpi_lfp")
LFP_HZ = 1000.0
PULSES = ("width", "equation", "biphasic")
# Amplitude: the paper's own 0-2 mA (Fig. 5 caption). Frequency: at 200 Hz the 5 ms pulse fills the
# whole period (our bound).
LIMITS = StimLimits(frequency_hz=(1.0, 200.0), amplitude=(0.0, DBS["amp"]), amplitude_units="mA", on_off=True)
DEFAULTS = {"gaps": None, "state": "pd", "dbs_scale": None, "ts_ms": TS_MS, "pulse": "width",
            "transient_ms": 1000.0, "dt_ms": DT_MS, "filter_order": 2, "th_inactivation": True}


def dbs_waveform(phase_ms: np.ndarray, period_ms: float, shape: str) -> np.ndarray:
    """The unit stimulation current `phase_ms` after a pulse starts."""
    d = DBS["width_ms"]
    if shape == "width":
        return (phase_ms < d).astype(float)
    if shape == "equation":
        # H(sin(2 pi t / rho)) [1 - H(sin(2 pi (t + delta) / rho))]
        up = phase_ms < period_ms / 2
        return (up & (np.mod(phase_ms + d, period_ms) >= period_ms / 2)).astype(float)
    b = BIPHASIC
    a0 = b["pw_ms"] + b["gw_ms"]
    return (np.where(phase_ms < b["pw_ms"], b["cathodic"], 0.0)
            + np.where((phase_ms >= a0) & (phase_ms < a0 + b["anodic_pws"] * b["pw_ms"]), b["anodic"], 0.0))


class BahadoriPlant:
    """`BahadoriPlant({"gaps": {...}, "state": "pd", "dbs_scale": ...}, seed)`; keys are `DEFAULTS`."""

    def __init__(self, config: dict[str, Any], seed: int = 0):
        if unknown := set(config) - set(DEFAULTS):
            raise ValueError(f"unknown config keys {sorted(unknown)}")
        self.config = c = {**DEFAULTS, **config}
        if c["gaps"] is None:
            raise ValueError("`gaps` is required: we didn't find these values in the paper (params.Gaps)")
        self.gaps = c["gaps"] if isinstance(c["gaps"], Gaps) else Gaps(**c["gaps"])
        if c["pulse"] not in PULSES:
            raise ValueError(f"pulse is one of {PULSES}")
        if c["ts_ms"] != int(c["ts_ms"]) or c["ts_ms"] < 1:
            raise ValueError("ts_ms must be a whole number of ms")
        self.seed = seed
        self._sos = butter(c["filter_order"], BETA_BAND_HZ, btype="bandpass", fs=LFP_HZ, output="sos")
        rate = 1000.0 / c["ts_ms"]
        self._caps = PlantCapabilities(
            stim=LIMITS,
            signals=(SignalSpec(ARV, "lfp", rate, "mean rectified 15-30 Hz STN LFP over one step"),
                     SignalSpec(POWER, "mA^2", rate, "mean square delivered current over one step"),
                     *(SignalSpec(n, "lfp", LFP_HZ, "population mean synaptic variable") for n in LFPS)),
            min_step_s=c["ts_ms"] / 1000.0,
            initial_stim=StimState(DBS["freq_hz"], DBS["amp"], DBS["width_ms"], False))
        self._specs = {s.name: s for s in self._caps.signals}

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        c = self.config
        self.net = Network(self.gaps, c["state"], self.seed, dt_ms=c["dt_ms"], th_inactivation=c["th_inactivation"])
        self._zi = np.zeros((self._sos.shape[0], 2))
        self._stim, self._n = self._caps.initial_stim, 0
        self._start = None      # step at which the running pulse train began
        self._amp = 0.0         # amplitude of the pulse in progress
        self._k0 = 0
        self.spikes: list[dict] = []
        n = round(max(c["transient_ms"], c["ts_ms"]) / c["ts_ms"])
        first = [self._advance(self._caps.initial_stim)[0] for _ in range(n)]
        self._k0, self.spikes = self.net.k, []
        return self._observe(0, first[-1:])

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, self._caps.min_step_s)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        old, self._stim = self._stim, self._stim.apply(command)
        if self._stim.frequency_hz != old.frequency_hz:
            self._start = None
        start, out = self._n, []
        for _ in range(n):
            out.append(self._advance(self._stim))
            self._n += 1
        return StepResult(self._observe(start, [o for o, _ in out]), Pulses.concat([p for _, p in out]), self._stim)

    # -- one ts_ms step

    def _advance(self, stim: StimState) -> tuple[dict, Pulses]:
        dt = self.net.dt
        n = round(self.config["ts_ms"] / dt)
        unit, pulses = self._current(stim, n, dt)
        scale = self.config["dbs_scale"]
        if scale is None:
            if unit.any():
                raise ValueError("`dbs_scale` (pA/um^2 per mA) is required to stimulate")
            scale = 0.0
        t0 = (self.net.k - self._k0) * dt
        out = self.net.step(unit * scale)
        self.spikes.append({p: (t - self._k0 * dt, i) for p, (t, i) in out["spikes"].items()})
        beta, self._zi = sosfilt(self._sos, out["lfp"][0], zi=self._zi)
        vals = {ARV: [float(np.abs(beta).mean())], POWER: [float(np.mean(unit ** 2))],
                **dict(zip(LFPS, out["lfp"]))}
        return vals, Pulses((t0 + pulses[0]) / 1000.0, pulses[1], np.full(len(pulses[0]), stim.pulse_width_ms))

    def _current(self, stim: StimState, n: int, dt: float):
        """The delivered current (mA) at each of `n` steps, and the pulses that start in them.

        The train runs from the moment stimulation is switched on (or its frequency changes) and
        keeps its phase at zero amplitude, so a controller that touches 0 doesn't shift it.
        """
        none = (np.zeros(0), np.zeros(0))
        if not stim.on:
            self._start = None
            return np.zeros(n), none
        if self._start is None:
            self._start, self._amp = self.net.k, 0.0
        period = 1000.0 / stim.frequency_hz
        t = (self.net.k - self._start + np.arange(n)) * dt
        number = np.floor(t / period + 1e-9)
        phase = np.maximum(t - number * period, 0.0)
        first = 0 if t[0] < dt / 2 else np.floor((t[0] - dt) / period + 1e-9) + 1   # first pulse to start here
        new = number >= first
        amp = np.where(new, stim.amplitude, self._amp)
        starts = np.flatnonzero(new & np.r_[True, np.diff(number) > 0])
        if len(starts) and stim.amplitude == 0:
            pulses = none
        else:
            pulses = (starts * dt, np.full(len(starts), stim.amplitude))
        self._amp = float(amp[-1])
        return amp * dbs_waveform(phase, period, self.config["pulse"]), pulses

    def _observe(self, start: int, steps: list[dict]) -> Observation:
        dt = self._caps.min_step_s
        values = {n: np.concatenate([np.asarray(s[n], dtype=float) for s in steps]) for n in self._specs}
        return Observation(start * dt, self._n * dt, values, self._specs)
