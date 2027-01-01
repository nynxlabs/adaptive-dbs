"""On-off and delayed-feedback pulsatile DBS (Popovych & Tass 2019, Sci Rep 9:10585, CC BY 4.0).

Our implementation, written from the paper. Four modes of one controller, each acting once per pulse:

    cDBS    A(t_n) = K                                    signal="constant", thresholds=None
    aDBS    the same, switched on and off                 signal="constant", thresholds=(on, off)
    cpLDF   A(t_n) = S(t_n), S = K (x(t - tau) - x(t))    signal="ldf",      thresholds=None
    apLDF   the same, switched on and off                 signal="ldf",      thresholds=(on, off)

x is the filtered LFP. Adaptive modes switch on when a local maximum of x exceeds Th_on and off
when one falls below Th_off, and hold in between.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam


class LocalMaximumSwitch:
    """On when a local maximum of the signal exceeds `th_on`, off when one falls below `th_off`."""

    def __init__(self, th_on: float, th_off: float):
        if th_on < th_off:
            raise ValueError("Th_on must be >= Th_off")
        self.th_on, self.th_off = th_on, th_off
        self.reset()

    def reset(self) -> None:
        self.on = False
        self._tail = np.zeros(0)

    def update(self, samples: np.ndarray) -> bool:
        """Take the next samples; returns the state after them. A maximum is a sample above the
        one before and not below the one after, so it's known one sample later."""
        x = np.concatenate([self._tail, samples])
        if len(x) >= 3:
            for v in x[1:-1][(x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:])]:
                if v > self.th_on:
                    self.on = True
                elif v < self.th_off:
                    self.on = False
        self._tail = x[-2:]
        return self.on


class PulsatileFeedback:
    """K, the ramp and (for delayed feedback) tau are required: the paper varies all of them.

    - `t_start_s`: stimulation, or the adaptive switching, starts here. The switch starts off.
    - `ramp_s`: K rises linearly from 0 to `K` over this time. `ramp_at="start"` does so
      once, from `t_start_s`; `"every_onset"` restarts it each time the switch turns on. The paper's
      "at the stimulation onset" fits both; the panels use "start".
    - `log` holds, per control period: its start (s), whether stimulation was on, and the mean of
      |S(t)| over it, the paper's amount of stimulation.
    """

    def __init__(self, biomarker: SignalNeed, K: float, *, signal: Literal["constant", "ldf"],
                 control_period_s: float, ramp_s: float, tau_s: float | None = None,
                 thresholds: tuple[float, float] | None = None, t_start_s: float = 0.0,
                 ramp_at: Literal["start", "every_onset"] = "start"):
        if signal not in ("constant", "ldf"):
            raise ValueError(f"unknown signal {signal!r}")
        if ramp_at not in ("start", "every_onset"):
            raise ValueError(f"unknown ramp_at {ramp_at!r}")
        if (signal == "ldf") != (tau_s is not None):
            raise ValueError("signal='ldf' needs tau_s, signal='constant' takes none")
        if tau_s is not None and tau_s <= 0 or ramp_s < 0:
            raise ValueError("tau_s must be > 0 and ramp_s >= 0")
        if biomarker.min_rate_hz is None:
            raise ValueError("biomarker needs min_rate_hz: the maxima and the delay are read sample by sample")
        self.biomarker, self.K, self.signal, self.tau_s = biomarker, K, signal, tau_s
        self.thresholds, self.t_start_s, self.ramp_s, self.ramp_at = thresholds, t_start_s, ramp_s, ramp_at
        self.period = control_period_s
        self.needs = ControllerNeeds(signals=(biomarker,), stim_params=frozenset({StimParam.ON, StimParam.AMPLITUDE}),
                                     control_period_s=control_period_s)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.switch = LocalMaximumSwitch(*self.thresholds) if self.thresholds else None
        self._past = np.zeros(0)       # the last tau of x, oldest first
        self._delay: int | None = None
        self._ramp_t0: float | None = None
        self._on, self._k = False, 0.0
        self.log: list[tuple[float, bool, float]] = []

    def _take(self, obs: Observation) -> None:
        """Read the last period's samples, and log what it delivered."""
        x = np.asarray(obs.values[self.biomarker.name], dtype=float)
        if not len(x):
            return
        if self.signal == "ldf" and self._delay is None:
            d = self.tau_s * obs.specs[self.biomarker.name].rate_hz
            self._delay = round(d)
            if abs(d - self._delay) > 1e-6 or self._delay < 1:
                raise ValueError(f"tau is {d} samples, not a whole number")
        if self.signal == "ldf":
            joined = np.concatenate([self._past, x])
            m = min(len(x), len(joined) - self._delay)     # samples whose delayed partner exists
            diff = joined[-m - self._delay:-self._delay] - joined[-m:] if m > 0 else np.zeros(0)
            self._s = float(diff[-1]) if m > 0 else 0.0
            amount = abs(self._k) * float(np.abs(diff).sum()) / len(x)
            self._past = joined[-self._delay:]
        else:
            amount = abs(self._k)
        self.log.append((obs.t_start_s, self._on, amount if self._on else 0.0))
        if self.switch is not None and obs.t_end_s > self.t_start_s:
            self.switch.update(x)

    def act(self, observation: Observation) -> StimCommand:
        self._take(observation)
        t = observation.t_end_s
        was = self._on
        started = t >= self.t_start_s - 1e-9
        self._on = started and (self.switch is None or self.switch.on)
        if self.ramp_at == "start":
            t0 = self.t_start_s
        else:
            if self._on and not was:
                self._ramp_t0 = t
            t0 = self._ramp_t0 if self._ramp_t0 is not None else t
        frac = 1.0 if self.ramp_s == 0 else min(max((t - t0) / self.ramp_s, 0.0), 1.0)
        self._k = self.K * frac if self._on else 0.0
        factor = 1.0 if self.signal == "constant" else (self._s if self._past.size else 0.0)
        return StimCommand(amplitude=self._k * factor, on=self._on)

    def end(self, observation: Observation) -> None:
        self._take(observation)
