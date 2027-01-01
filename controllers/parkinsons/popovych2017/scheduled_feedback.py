"""Pulsatile linear and nonlinear delayed feedback whose gain follows a written schedule.

Popovych, Lysyansky & Tass 2017 (Sci Rep 7:1033, CC BY 4.0), our implementation, from the paper.
x is the filtered LFP, and the pulse that starts at t_p gets the size S(t_p):

    constant  S = K                                                          HF DBS (Supplement S3)
    ldf       S = K (x(t - tau) - x(t))                                      Eq. 6
    ndf       S = K [x(t - tau)(x^2 - y^2) + 2 x y y(t - tau)]               Eq. 7
              with y(t) = x(t - T/4), T the LFP's mean period

The paper raises K slowly, or steps it and carries the network's state on; `schedule` holds both.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam


class Schedule:
    """K(t) from `points` [(t_s, K), ...]: 0 before the first one and the last K after the end. `hold` keeps
    each K until the next point; otherwise K runs in a straight line between points."""

    def __init__(self, points, hold: bool):
        t, k = np.array([p[0] for p in points], dtype=float), np.array([p[1] for p in points], dtype=float)
        if not len(t) or (np.diff(t) <= 0).any():
            raise ValueError("schedule needs points at increasing times")
        self.t, self.k, self.hold = t, k, hold

    def __call__(self, t: float) -> float:
        t += 1e-9                                   # a pulse on a point belongs to that point
        if t < self.t[0]:
            return 0.0
        if self.hold:
            return float(self.k[np.searchsorted(self.t, t, "right") - 1])
        return float(np.interp(t, self.t, self.k))


class ScheduledFeedback:
    """One pulse size per control period (one pulse). `log` holds, per period, its start (s), K and
    the mean of |S(t)| over it: the paper's amount of stimulation. A delay that
    isn't a whole number of samples is read between the two nearest ones (our choice)."""

    def __init__(self, biomarker: SignalNeed, schedule: Schedule, *, signal: Literal["constant", "ldf", "ndf"],
                 control_period_s: float, tau_s: float | None = None, period_s: float | None = None):
        if signal not in ("constant", "ldf", "ndf"):
            raise ValueError(f"unknown signal {signal!r}")
        if (signal != "constant") != (tau_s is not None) or (signal == "ndf") != (period_s is not None):
            raise ValueError("ldf needs tau_s, ndf tau_s and period_s (the LFP's mean period), constant neither")
        if tau_s is not None and tau_s <= 0 or period_s is not None and period_s <= 0:
            raise ValueError("tau_s and period_s must be > 0")
        if biomarker.min_rate_hz is None:
            raise ValueError("biomarker needs min_rate_hz: the delays are read from its samples")
        self.biomarker, self.schedule, self.signal = biomarker, schedule, signal
        self.tau_s, self.period_s = tau_s, period_s
        self.needs = ControllerNeeds(signals=(biomarker,), stim_params=frozenset({StimParam.ON, StimParam.AMPLITUDE}),
                                     control_period_s=control_period_s)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self._past = np.zeros(0)                    # x, long enough for the longest delay, oldest first
        self._s = 0.0                               # S(now) / K
        self._k = 0.0
        self.log: list[tuple[float, float, float]] = []

    def _shape(self, x: np.ndarray, m: int, rate: float) -> np.ndarray:
        """S(t) / K at the last m samples of x; 0 where a delayed sample doesn't exist yet."""
        def back(delay_s: float) -> np.ndarray:
            d = delay_s * rate
            i = int(np.floor(d + 1e-6))
            f = max(d - i, 0.0) if d - i > 1e-6 else 0.0
            at = np.arange(len(x) - m, len(x)) - i
            old = np.where(at >= 0, x[np.maximum(at, 0)], np.nan)
            if f:
                old = (1 - f) * old + f * np.where(at >= 1, x[np.maximum(at - 1, 0)], np.nan)
            return old

        now, xd = x[-m:], back(self.tau_s)
        if self.signal == "ldf":
            s = xd - now
        else:
            q = self.period_s / 4
            y, yd = back(q), back(self.tau_s + q)
            s = xd * (now**2 - y**2) + 2 * now * y * yd
        return np.nan_to_num(s, nan=0.0)

    def _take(self, obs: Observation) -> None:
        x = np.asarray(obs.values[self.biomarker.name], dtype=float)
        if not len(x):
            return
        if self.signal == "constant":
            amount = abs(self._k)
        else:
            rate = obs.specs[self.biomarker.name].rate_hz
            joined = np.concatenate([self._past, x])
            s = self._shape(joined, len(x), rate)
            self._s = float(s[-1])
            amount = abs(self._k) * float(np.abs(s).mean())
            keep = int(np.ceil((self.tau_s + (self.period_s or 0.0) / 4) * rate)) + 2
            self._past = joined[-keep:]
        self.log.append((obs.t_start_s, self._k, amount))

    def act(self, observation: Observation) -> StimCommand:
        self._take(observation)
        self._k = self.schedule(observation.t_end_s)
        s = self._k * (1.0 if self.signal == "constant" else self._s)
        return StimCommand(amplitude=s, on=self._k != 0)

    def end(self, observation: Observation) -> None:
        self._take(observation)
