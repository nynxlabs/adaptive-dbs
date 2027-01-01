"""Multisite linear delayed feedback (Popovych & Tass 2018, Front Physiol 9:46, CC BY 4.0).

Our implementation, from the paper. x is the filtered LFP, and each of the four sites gets its own signal
(Eq. 7 and 9):

    direct        S_i = K x(t - tau_i)              i = 1, 2;   S_3 = -S_1, S_4 = -S_2
    differential  S_i = K (x(t - tau_i) - x(t))                 S_3 = K (-x(t - tau_1) - x(t)), S_4 alike
    with tau_i = (11 - 2 (i - 1)) / 8 tau, so tau_1 - tau_2 = tau / 4
"""
from __future__ import annotations

import math

import numpy as np


class MultisiteFeedback:
    """The four signals per unit of gain K, updated one sample of x at a time. A delay that isn't a
    whole number of samples is read between the two nearest ones. 0 until x reaches back far enough."""

    sites = 4

    def __init__(self, tau_ms: float, *, differential: bool, rate_hz: float):
        if tau_ms <= 0:
            raise ValueError("tau must be > 0")
        self.tau_ms, self.differential = tau_ms, differential
        self._delays = []
        for i in (1, 2):
            d = (11 - 2 * (i - 1)) / 8 * tau_ms * rate_hz / 1000.0          # in samples
            k = math.floor(d + 1e-6)
            self._delays.append((k, max(d - k, 0.0)))
        self._size = max(k for k, _ in self._delays) + 2
        self.reset()

    def reset(self) -> None:
        self._ring = [0.0] * self._size
        self._n = 0                                         # samples taken

    def update(self, x: float) -> np.ndarray:
        """Take x(t); returns (S_1, S_2, S_3, S_4) / K at t."""
        ring, size, n = self._ring, self._size, self._n
        ring[n % size] = x
        self._n = n + 1
        if n < size:
            return np.zeros(4)
        a, b = ((1 - f) * ring[(n - k) % size] + f * ring[(n - k - 1) % size] for k, f in self._delays)
        s = np.array([a, b, -a, -b])
        return s - x if self.differential else s
