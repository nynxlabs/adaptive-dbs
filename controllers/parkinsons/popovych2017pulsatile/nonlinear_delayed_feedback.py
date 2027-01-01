"""Linear and nonlinear delayed feedback, and LDF that finds its own K and tau (Popovych, Lysyansky,
Rosenblum, Pikovsky & Tass 2017, PLOS ONE 12:e0173363, CC BY 4.0).

Our implementation, written from the paper. x is the filtered LFP, T its mean period, y(t) = x(t - T/4):

    LDF (Eq. 6)   Istim = K (x(t - tau) - x(t))
    NDF (Eq. 7)   Istim = K x(t - tau) (x^2 - y^2) + 2 K x y y(t - tau)  = Re[K Z^2(t) Z*(t - tau)], Z = x + iy

The command's amplitude is Istim at the end of the last control period. The plant decides what that
drives: the current itself (smooth feedback) or the next pulse (pulsatile feedback).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam


class DelayLine:
    """The last `span` samples of a signal, readable at any delay (linear between samples)."""

    def __init__(self, span: int):
        self.span = span
        self._buf = np.zeros(8 * span + 1024)
        self.n = 0                      # samples held

    def push(self, x: np.ndarray) -> None:
        if len(x) > len(self._buf) - self.span:
            raise ValueError("block too long for the delay line")
        if self.n + len(x) > len(self._buf):
            keep = min(self.n, self.span)
            self._buf[:keep] = self._buf[self.n - keep:self.n].copy()
            self.n = keep
        self._buf[self.n:self.n + len(x)] = x
        self.n += len(x)

    def last(self, m: int, delay: float) -> np.ndarray:
        """The signal at the last m samples' times minus `delay` samples."""
        d = math.floor(delay)
        frac = delay - d
        if frac < 1e-9:
            d, frac = d, 0.0
        elif frac > 1 - 1e-9:
            d, frac = d + 1, 0.0
        lo, hi = self.n - m - d, self.n - d
        if lo - (frac > 0) < 0:
            raise ValueError("the signal isn't known that far back yet")
        v = self._buf[lo:hi]
        return v if not frac else (1 - frac) * v + frac * self._buf[lo - 1:hi - 1]


@dataclass(frozen=True)
class Calibration:
    """Eq. (8)-(9): K and tau grow while the LFP amplitude X = sqrt(x^2 + (mu omega w)^2) is over its
    cutoffs. Time is in ms (our reading)."""

    mu_ms: float = 2000.0
    a1: float = 4000.0
    a2: float = 500.0
    b1: float = 7.5e-6
    b2: float = 5e-4
    x1: float = 0.005
    x2: float = 0.028

    def rates(self, amp: float) -> tuple[float, float]:
        """(dK/dt, dtau/dt) per ms at LFP amplitude `amp`."""
        g = 1.0 + math.tanh(self.a1 * (amp - self.x1))
        return self.b1 * amp * g, self.b2 * amp * g * (1.0 + math.tanh(self.a2 * (amp - self.x2)))


class DelayedFeedback:
    """K, tau and T are required (the paper varies K and tau, and T goes with the network).

    - `t_start_s`: stimulation starts here at full K (no ramp is described). The signal's history
      must reach back tau + T/4 by then.
    - `calibration`: K and tau then move by Eq. (8)-(9) from their given values, which the paper sets
      to 0; LDF only. tau past `tau_max_s` is an error, not a clip.
    - `log`: per control period, its start (s) and the mean of |Istim(t)| over it, read from the
      smooth signal as the paper does for both deliveries; 0 before the start.
    - `path`: with calibration, (time s, K, tau s, X), ten times a second.
    """

    def __init__(self, biomarker: SignalNeed, K: float, *, law: Literal["ldf", "ndf"], tau_s: float,
                 period_s: float, control_period_s: float, t_start_s: float,
                 calibration: Calibration | None = None, tau_max_s: float = 0.4):
        if law not in ("ldf", "ndf"):
            raise ValueError(f"unknown law {law!r}")
        if biomarker.min_rate_hz is None:
            raise ValueError("biomarker needs min_rate_hz: the delays are read sample by sample")
        if calibration is not None and law != "ldf":
            raise ValueError("Eq. (9) calibrates LDF only")
        if not 0 <= tau_s <= tau_max_s or tau_s == 0 and calibration is None or period_s <= 0:
            raise ValueError("needs 0 < tau_s <= tau_max_s and period_s > 0")
        self.biomarker, self.law, self.period_s, self.t_start_s = biomarker, law, period_s, t_start_s
        self.K0, self.tau0_s, self.calibration, self.tau_max_s = K, tau_s, calibration, tau_max_s
        self.needs = ControllerNeeds(signals=(biomarker,), stim_params=frozenset({StimParam.ON, StimParam.AMPLITUDE}),
                                     control_period_s=control_period_s)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.K, self.tau_s, self.w = self.K0, self.tau0_s, 0.0
        self._line: DelayLine | None = None
        self._on, self._s = False, 0.0
        self.log: list[tuple[float, float]] = []
        self.path: list[tuple[float, float, float, float]] = []

    def signal(self, m: int, rate: float) -> np.ndarray:
        """Istim at the last m samples."""
        at, d = self._line.last, self.tau_s * rate
        x = at(m, 0.0)
        if self.law == "ldf":
            return self.K * (at(m, d) - x)
        q = self.period_s / 4 * rate
        y = at(m, q)
        return self.K * (at(m, d) * (x * x - y * y) + 2 * x * y * at(m, d + q))

    def _calibrate(self, x: np.ndarray, t0: float, dt_ms: float) -> None:
        c, omega = self.calibration, 2 * math.pi / (self.period_s * 1000.0)
        h = dt_ms * len(x)
        self.w += h / c.mu_ms * (float(x.mean()) - self.w)
        amp = math.hypot(float(x[-1]), c.mu_ms * omega * self.w)
        if self._on:
            dk, dtau = c.rates(amp)
            self.K += h * dk
            self.tau_s += h * dtau / 1000.0
            if self.tau_s > self.tau_max_s:
                raise RuntimeError(f"the calibration drove tau past {self.tau_max_s} s")
        if not self.path or t0 - self.path[-1][0] >= 0.1 - 1e-9:
            self.path.append((t0, self.K, self.tau_s, amp))

    def _take(self, obs: Observation) -> None:
        x = np.asarray(obs.values[self.biomarker.name], dtype=float)
        if not len(x):
            return
        rate = obs.specs[self.biomarker.name].rate_hz
        if self._line is None:
            self._line = DelayLine(int((self.tau_max_s + self.period_s / 4) * rate) + 2 + len(x))
        self._line.push(x)
        if self.calibration is not None:
            self._calibrate(x, obs.t_start_s, 1000.0 / rate)
        amount = 0.0
        if self._on or obs.t_end_s >= self.t_start_s - 1e-9:
            s = self.signal(len(x) if self._on else 1, rate)
            self._s = float(s[-1])
            amount = float(np.abs(s).mean()) if self._on else 0.0
        self.log.append((obs.t_start_s, amount))

    def act(self, observation: Observation) -> StimCommand:
        self._take(observation)
        self._on = observation.t_end_s >= self.t_start_s - 1e-9
        return StimCommand(amplitude=self._s if self._on else 0.0, on=self._on)

    def end(self, observation: Observation) -> None:
        self._take(observation)
