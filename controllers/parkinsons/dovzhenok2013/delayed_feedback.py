"""Delayed-feedback stimulation as Dovzhenok, Park, Worth & Rubchinsky (2013) build it (PLoS ONE 8:e58264).

Our implementation, written from the paper (CC BY 4.0; Methods, Stimulation Setup, and Fig. 2). At each
electrode the recorded LFP X(t) goes through

    filter      x'' + alpha_f x' + w^2 x = X(t),   w = 2 pi / T,   alpha_f = w
    delays      d(t) = x~(t - tau) - x~(t),        x~(t) = x(t - tau_s),   tau = T/2
    bound       I(t) = 2 K_f (1 / (1 + exp(-C1 d(t) / 14)) - 0.5),   so |I| < K_f

T is the mean burst period without stimulation. The paper's Fig. 4 uses T ~ 100 ms, tau_s = tau = 50 ms and
C1 = 0.04. T, tau_s, C1 and K_f are required here; tau and alpha_f follow from T unless you set them. Time is in
ms, our choice, and the size of C1 depends on it.

The class works on many lanes and sites at once. The electrodes' weights belong to the plant.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm
from scipy.special import expit

SLOPE = 14.0  # the divisor in the paper's bounding function


def _whole(delay_ms: float, dt_ms: float, name: str) -> int:
    k = round(delay_ms / dt_ms)
    if k < 1 or not math.isclose(k * dt_ms, delay_ms, rel_tol=1e-9):
        raise ValueError(f"{name} = {delay_ms} ms has to be a whole number (at least 1) of {dt_ms} ms steps")
    return k


class DampedOscillatorFilter:
    """x'' + damping x' + w^2 x = X, exact for an input that is linear between samples."""

    def __init__(self, period_ms: float, damping_per_ms: float, dt_ms: float):
        w = 2.0 * math.pi / period_ms
        m = np.zeros((4, 4))
        m[0, 1], m[1, 0], m[1, 1], m[1, 2] = dt_ms, -w * w * dt_ms, -damping_per_ms * dt_ms, dt_ms
        m[2, 3] = 1.0
        e = expm(m)
        self._phi, self._now, self._slope = e[:2, :2], e[:2, 2], e[:2, 3]
        self.w, self.damping = w, damping_per_ms
        self.reset()

    def reset(self) -> None:
        self._z: np.ndarray | None = None

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """x at the time of this sample. It starts at rest at the first one."""
        X = np.asarray(X, dtype=float)
        if self._z is None:
            self._z = np.zeros((2, *X.shape))
        else:
            self._z = (np.tensordot(self._phi, self._z, 1) + np.multiply.outer(self._now, self._last)
                       + np.multiply.outer(self._slope, X - self._last))
        self._last = X
        return self._z[0]


class DelayedFeedback:
    """One loop, stepped with the plant:

        I = feedback.current(0.0)    # at t_n; needs only samples up to t_n - tau_s
        feedback.observe(X)          # the LFP at t_n
        feedback.current(0.5)        # half a step later, for the integration step that follows

    `K_f` is a number or (lanes, 1). Before `observe` has filled the delays, the missing past is zero.
    """

    def __init__(self, *, period_ms: float, tau_s_ms: float, C1: float, K_f: float | np.ndarray, dt_ms: float,
                 tau_ms: float | None = None, damping_per_ms: float | None = None):
        self.K_f, self.C1 = np.asarray(K_f, dtype=float), float(C1)
        if np.any(self.K_f < 0):
            raise ValueError("K_f is a gain: it can't be negative")
        self.filter = DampedOscillatorFilter(period_ms, 2.0 * math.pi / period_ms if damping_per_ms is None
                                             else damping_per_ms, dt_ms)
        self._near = _whole(tau_s_ms, dt_ms, "tau_s")
        self._far = self._near + _whole(period_ms / 2.0 if tau_ms is None else tau_ms, dt_ms, "tau")
        self.reset()

    def reset(self) -> None:
        self.filter.reset()
        self._buf: np.ndarray | None = None  # ring of past x
        self._n = 0  # samples observed so far; the next one belongs to t_n

    def observe(self, X: np.ndarray) -> None:
        x = self.filter(X)
        if self._buf is None:
            self._buf = np.zeros((self._far + 1, *x.shape))
        self._buf[self._n % len(self._buf)] = x
        self._n += 1

    def _past(self, k: int) -> np.ndarray | float:
        return 0.0 if k < 0 or self._buf is None else self._buf[k % len(self._buf)]

    def difference(self, offset: float) -> np.ndarray | float:
        """d at t + offset steps, where t is the next sample's time (offset 0), or the last one's (0.5)."""
        if offset == 0.0:
            return self._past(self._n - self._far) - self._past(self._n - self._near)
        if offset == 0.5:
            k = self._n - 1
            far = self._past(k - self._far) + self._past(k + 1 - self._far)
            near = self._past(k - self._near) + self._past(k + 1 - self._near)
            return 0.5 * (far - near)
        raise ValueError("offset: 0.0 or 0.5")

    def current(self, offset: float = 0.0) -> np.ndarray:
        """The electrodes' own current, before it spreads."""
        return 2.0 * self.K_f * (expit(self.C1 * self.difference(offset) / SLOPE) - 0.5)
