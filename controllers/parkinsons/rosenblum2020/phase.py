"""Phase and amplitude of a rhythm from one measured signal, sample by sample (Rosenblum 2020, Eqs. 2-5).

    u'' + alpha u' + omega0^2 u = X(t)          a damped oscillator tuned to the rhythm
    mu d' + d = u'                              a slow integrator, a quarter cycle behind
    x = alpha u',  y = alpha omega0 mu d,  phase = atan2(y, x),  amplitude = sqrt(x^2 + y^2)

It uses past samples only. The three linear equations are solved exactly for a signal that is constant between two
samples at their mean. The phase is a protophase: it's 0 near the signal's peak and rises with time.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm


class PhaseDevice:
    """`omega0` in rad/s, `alpha` in 1/s, `mu` in s (the paper wants mu large)."""

    def __init__(self, omega0: float, alpha: float, mu: float, period_s: float):
        if min(omega0, alpha, mu, period_s) <= 0:
            raise ValueError("omega0, alpha, mu and period_s must be positive")
        self.alpha, self._y_scale = alpha, alpha * omega0 * mu
        a = np.array([[0.0, 1.0, 0.0, 0.0], [-omega0**2, -alpha, 0.0, 1.0], [0.0, 1.0 / mu, -1.0 / mu, 0.0],
                      [0.0, 0.0, 0.0, 0.0]])  # u, u', d, X
        self._m = [[float(v) for v in row] for row in expm(a * period_s)[:3]]
        self.reset()

    def reset(self) -> None:
        self._s = (0.0, 0.0, 0.0)
        self._last: float | None = None
        self.phase, self.amplitude = 0.0, 0.0

    def update(self, sample: float) -> None:
        """Take the next sample. The first one only starts the clock."""
        if self._last is not None:
            u, v, d = self._s
            x = 0.5 * (self._last + sample)
            self._s = tuple(r[0] * u + r[1] * v + r[2] * d + r[3] * x for r in self._m)
            cx, cy = self.alpha * self._s[1], self._y_scale * self._s[2]
            self.phase, self.amplitude = math.atan2(cy, cx), math.hypot(cx, cy)
        self._last = sample
