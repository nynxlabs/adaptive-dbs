"""Beta readouts from an LFP stream, as the clinical adaptive-DBS systems compute them, and the
wrapper that puts one in front of a baseline controller.

- `BetaStream`: band-pass the LFP around the beta peak, causally, sample by sample, rectify it and
  take a moving average (Little et al. 2013 and 2016, Tinkhauser et al. 2017; 400 ms there).
- `OnLfp`: runs a controller that reads one beta value on a plant that records an LFP. It feeds
  the stream every control period, calls the controller at the controller's own (slower or equal)
  period, and holds its command in between.
- `AmplitudeOnly`: runs a controller that switches stimulation on and off on a plant that only
  accepts an amplitude (such as Fleming 2020's): off becomes 0.

We didn't find the filter's type or order, so `order` has no default and the Butterworth design is
ours. Needs scipy (the `signal` extra). licenses.yaml: `core`; facts from `controller.little2013`.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from adapters.interface import (
    ControllerNeeds,
    Observation,
    SignalNeed,
    SignalSpec,
    StimCommand,
    StimParam,
    whole_steps,
)


class BetaStream:
    """Streaming beta amplitude of one LFP. `push(samples)` returns the value after the last sample,
    or None until `window_s` of LFP has been seen. Units: the LFP's."""

    def __init__(self, fs: float, center_hz: float, half_width_hz: float, *, window_s: float,
                 order: int):
        from scipy.signal import butter
        lo, hi = center_hz - half_width_hz, center_hz + half_width_hz
        if not 0 < lo < hi < fs / 2:
            raise ValueError(f"band {lo}-{hi} Hz doesn't fit below Nyquist ({fs / 2} Hz)")
        self.n = int(round(window_s * fs))
        if self.n < 1:
            raise ValueError("window_s must hold at least one sample")
        self.fs, self.center_hz, self.half_width_hz = float(fs), float(center_hz), float(half_width_hz)
        self.window_s, self.order = float(window_s), int(order)
        self._sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
        self.reset()

    def reset(self) -> None:
        self._zi = np.zeros((self._sos.shape[0], 2))
        self._tail = np.zeros(0)   # the last n rectified samples
        self.seen = 0

    def series(self, samples) -> np.ndarray:
        """Feed `samples`; the readout after each one (NaN while the window is filling)."""
        from scipy.signal import sosfilt
        x = np.asarray(samples, dtype=float).ravel()
        if not x.size:
            return np.zeros(0)
        y, self._zi = sosfilt(self._sos, x, zi=self._zi)
        buf = np.concatenate([self._tail, np.abs(y)])
        c = np.concatenate([[0.0], np.cumsum(buf)])
        end = np.arange(len(buf) - x.size, len(buf)) + 1
        out = np.full(x.size, np.nan)
        ok = end >= self.n
        out[ok] = (c[end[ok]] - c[end[ok] - self.n]) / self.n
        self._tail, self.seen = buf[-self.n:], self.seen + x.size
        return out

    def push(self, samples) -> float | None:
        self.series(samples)
        return float(self._tail.mean()) if len(self._tail) == self.n else None

    def describe(self) -> dict:
        return {k: getattr(self, k) for k in ("fs", "center_hz", "half_width_hz", "window_s", "order")}


class OnLfp:
    """Run `inner` (one beta signal in, a `StimCommand` out) on the LFP through a `BetaStream`.

    The wrapper acts every `control_period_s`; `inner` acts at its own period, a whole number of
    those, on the stream's newest value. `values` keeps what it was given, for the record.
    """

    def __init__(self, inner, stream: BetaStream, lfp: SignalNeed, *, control_period_s: float):
        if len(inner.needs.signals) != 1:
            raise ValueError("the wrapped controller must read exactly one signal")
        n = whole_steps(inner.needs.control_period_s, control_period_s)
        if n is None:
            raise ValueError("the controller's period must be a whole number of control periods")
        self.inner, self.stream, self.lfp, self.every = inner, stream, lfp, n
        self.need = inner.needs.signals[0]
        self.needs: ControllerNeeds = replace(
            inner.needs, signals=(replace(lfp, min_rate_hz=stream.fs),), control_period_s=control_period_s)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.inner.reset(seed)
        self.stream.reset()
        self.k, self.command, self.values = 0, StimCommand(), []

    def act(self, observation: Observation) -> StimCommand:
        spec = observation.specs.get(self.lfp.name)
        if spec is not None and abs(spec.rate_hz - self.stream.fs) > 1e-6 * self.stream.fs:
            raise ValueError(f"the LFP is sampled at {spec.rate_hz} Hz, the readout expects {self.stream.fs}")
        value = self.stream.push(observation.values[self.lfp.name])
        if self.k % self.every == 0:
            name = self.need.name
            self.command = self.inner.act(Observation(
                observation.t_start_s, observation.t_end_s,
                {name: np.array([] if value is None else [value])},
                {name: SignalSpec(name, self.need.units, 1.0 / self.inner.needs.control_period_s)}))
            self.values.append(value)
        self.k += 1
        return self.command


class AmplitudeOnly:
    """Drop the on/off switch from `inner`'s commands, sending amplitude 0 for off."""

    def __init__(self, inner):
        if StimParam.AMPLITUDE not in inner.needs.stim_params:
            raise ValueError("the wrapped controller must set an amplitude")
        lo, hi = inner.needs.stim_ranges[StimParam.AMPLITUDE]
        self.inner = inner
        self.needs = replace(
            inner.needs, stim_params=inner.needs.stim_params - {StimParam.ON},
            stim_ranges={**inner.needs.stim_ranges, StimParam.AMPLITUDE: (min(lo, 0.0), hi)})

    def reset(self, seed: int) -> None:
        self.inner.reset(seed)

    def act(self, observation: Observation) -> StimCommand:
        cmd = self.inner.act(observation)
        return replace(cmd, on=None, amplitude=0.0 if cmd.on is False else cmd.amplitude)
