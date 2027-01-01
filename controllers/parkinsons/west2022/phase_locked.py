"""Burst-gated, phase-locked sinusoidal stimulation (West et al. 2022, "Modelling phase locked
stimulation of motor cortex using activity in the subthalamic nucleus").

Every 25 ms, from the last 3 s of the sensed signal:

1. pad with 1 s of zeros on each side and band-pass at 14-21 Hz with a zero-phase 4th-order Butterworth;
2. the envelope is the magnitude of the analytic signal, read 25 ms before now;
3. if it exceeds `threshold` and no stimulation ran in the last 500 ms, stimulate for 500 ms;
4. the sensed phase is extrapolated at 18 Hz from the last positive-going zero crossing (phase 0 there),
   and the stimulus is A sin(phi_sense + shift), its phase renewed at every update.

`amplitude` (1/4 of the noise SD in the Methods) and `threshold` (the 75th percentile of the unstimulated
envelope, `envelope_threshold`) are required. Our choices: crossings are interpolated linearly and sought up to
now; 4 is the design order given to the Butterworth routine; the threshold comes from the whole record's
envelope, while the live one, read 25 ms before a zero-padded end, is about a third lower on a steady 18 Hz
sine; nothing is delivered until 3 s are buffered.

`policy` picks the paper's comparators: "phase_locked", or "fixed_phase" (18 Hz at a constant phase that
ignores the sensed one, same gate). `Playback` replays a recorded run. With `amplitude=0` the
gate still runs, which marks the epochs an unstimulated run would have been stimulated in.

Source: the paper (CC BY 4.0, doi 10.1371/journal.pcbi.1009887), from its text only; our implementation.
licenses.yaml: `controller.west2022`.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

BAND_HZ = (14.0, 21.0)
CENTRE_HZ = 18.0
UPDATE_S = 0.025
GATE_DELAY_S = 0.025
BUFFER_S, PAD_S = 3.0, 1.0
BURST_S, REFRACTORY_S = 0.5, 0.5
ORDER = 4
PERCENTILE = 75.0
PHASES_RAD = tuple(math.radians(d) for d in range(0, 360, 30))   # the 12 bins

_SETS = frozenset({StimParam.FREQUENCY, StimParam.AMPLITUDE, StimParam.PHASE, StimParam.ON})


@lru_cache(maxsize=32)
def _sos(band: tuple[float, float], rate_hz: float, order: int):
    return butter(order, band, "bandpass", fs=rate_hz, output="sos")


def bandpass(x: np.ndarray, rate_hz: float, band=BAND_HZ, order: int = ORDER, pad_s: float = PAD_S) -> np.ndarray:
    """Zero-phase band-pass along axis 0 with `pad_s` of zeros on each side; the pads are kept."""
    n = round(pad_s * rate_hz)
    x = np.pad(np.asarray(x, float), [(n, n)] + [(0, 0)] * (np.ndim(x) - 1))
    return sosfiltfilt(_sos(tuple(band), rate_hz, order), x, axis=0, padtype=None)


def envelope_threshold(baseline: np.ndarray, rate_hz: float, percentile: float = PERCENTILE,
                       band=BAND_HZ, order: int = ORDER) -> float:
    """The gate: a percentile of the band envelope of a whole unstimulated record."""
    baseline = np.asarray(baseline, float)
    n = round(PAD_S * rate_hz)
    env = np.abs(hilbert(bandpass(baseline - baseline.mean(), rate_hz, band, order)))[n:-n]
    return float(np.percentile(env, percentile))


def sense(window: np.ndarray, rate_hz: float, band=BAND_HZ, order: int = ORDER, centre_hz: float = CENTRE_HZ,
          gate_delay_s: float = GATE_DELAY_S) -> tuple[float, float | None]:
    """(envelope `gate_delay_s` ago, phase now in [0, 2 pi) or None without a crossing).

    The last sample of `window` is now. The window's mean is removed first: the padding is zeros.
    """
    n = round(PAD_S * rate_hz)
    y = bandpass(window - window.mean(), rate_hz, band, order)
    last = n + len(window) - 1
    env = float(np.abs(hilbert(y))[last - round(gate_delay_s * rate_hz)])
    y = y[n:last + 1]
    up = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    if not len(up):
        return env, None
    k = up[-1]
    crossing = k + y[k] / (y[k] - y[k + 1])
    since = (len(y) - 1 - crossing) / rate_hz
    return env, (2 * math.pi * centre_hz * since) % (2 * math.pi)


class PhaseLocked:
    def __init__(self, *, shift_rad: float, amplitude: float, threshold: float, signal: str = "stn_v",
                 units: str = "model units", rate_hz: float = 1000.0, amplitude_units: str | None = None,
                 policy: Literal["phase_locked", "fixed_phase"] = "phase_locked",
                 band_hz: tuple[float, float] = BAND_HZ, centre_hz: float = CENTRE_HZ, order: int = ORDER):
        if policy not in ("phase_locked", "fixed_phase"):
            raise ValueError("policy is 'phase_locked' or 'fixed_phase'")
        if not (math.isfinite(threshold) and threshold >= 0 and amplitude >= 0):
            raise ValueError("need amplitude >= 0 and a finite threshold >= 0")
        self.shift, self.amplitude, self.threshold = float(shift_rad), float(amplitude), float(threshold)
        self.signal, self.rate_hz, self.policy = signal, float(rate_hz), policy
        self.band, self.centre_hz, self.order = tuple(band_hz), float(centre_hz), order
        self._size = round(BUFFER_S * rate_hz)
        self.needs = ControllerNeeds(
            signals=(SignalNeed(signal, units, min_rate_hz=rate_hz),), stim_params=_SETS,
            stim_ranges={StimParam.AMPLITUDE: (0.0, self.amplitude)}, amplitude_units=amplitude_units,
            control_period_s=UPDATE_S)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self._buffer = np.zeros(0)
        self._k = 0                      # update number
        self._until = -1                 # stimulating for updates < _until
        self._phase = 0.0
        self.bursts: list[float] = []    # start of each stimulation, s on the controller's clock
        self.commands: list[StimCommand] = []

    def act(self, observation: Observation) -> StimCommand:
        self._buffer = np.concatenate([self._buffer, observation.values[self.signal]])[-self._size:]
        command = self._decide()
        self.commands.append(command)
        self._k += 1
        return command

    def _decide(self) -> StimCommand:
        off = StimCommand(on=False)
        burst, rest = round(BURST_S / UPDATE_S), round(REFRACTORY_S / UPDATE_S)
        running = self._k < self._until
        waiting = self.bursts and self._k < self._until + rest
        if len(self._buffer) < self._size or (waiting and not running):
            return off
        envelope, phase = sense(self._buffer, self.rate_hz, self.band, self.order, self.centre_hz)
        if not running:
            if envelope <= self.threshold or phase is None:
                return off
            self._until = self._k + burst
            self.bursts.append(self._k * UPDATE_S)
        if self.policy == "fixed_phase":        # one 18 Hz sine from the start of the run
            phase = 2 * math.pi * self.centre_hz * self._k * UPDATE_S
        elif phase is None:                     # no crossing: carry the last phase forward
            phase = self._phase + 2 * math.pi * self.centre_hz * UPDATE_S
        self._phase = phase
        return StimCommand(frequency_hz=self.centre_hz, amplitude=self.amplitude, on=True,
                           phase_rad=(phase + self.shift) % (2 * math.pi))


class Playback:
    """Replays another run's commands on a new run ("played back" stimulation patterns)."""

    def __init__(self, commands: Sequence[StimCommand], needs: ControllerNeeds):
        self._recorded, self.needs = tuple(commands), needs
        self.reset(0)

    def reset(self, seed: int) -> None:
        self._k = 0

    def act(self, observation: Observation) -> StimCommand:
        k, self._k = self._k, self._k + 1
        return self._recorded[k] if k < len(self._recorded) else StimCommand(on=False)
