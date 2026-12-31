"""A phase response curve as a Fourier series: what a plant's neuron hands to a phase-based controller.

Z(theta) = mean + sum_k [cos_k cos(k theta) + sin_k sin(k theta)], theta in radians, 0 at the spike. With
dtheta/dt = omega + Z(theta) u, Z is in rad per ms and per unit of the input u.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit


@njit(cache=True)
def series(theta: float, mean: float, cos: np.ndarray, sin: np.ndarray) -> tuple[float, float, float]:
    """(Z, dZ/dtheta, d2Z/dtheta2) at one phase."""
    c1, s1 = math.cos(theta), math.sin(theta)
    c, s, z, d, dd = 1.0, 0.0, mean, 0.0, 0.0
    for i in range(len(cos)):
        c, s = c * c1 - s * s1, s * c1 + c * s1  # cos and sin of (i + 1) theta
        k = i + 1.0
        even = cos[i] * c + sin[i] * s
        z += even
        d += k * (sin[i] * c - cos[i] * s)
        dd -= k * k * even
    return z, d, dd


@njit(cache=True)
def _series_many(theta, mean, cos, sin):
    out = np.empty((3, len(theta)))
    for i in range(len(theta)):
        out[0, i], out[1, i], out[2, i] = series(theta[i], mean, cos, sin)
    return out


@dataclass(frozen=True)
class PhaseResponse:
    """`period_ms` is the unforced period; the arrays hold harmonics 1, 2, ..."""

    period_ms: float
    mean: float
    cos: np.ndarray
    sin: np.ndarray

    def __post_init__(self) -> None:
        for name in ("cos", "sin"):
            object.__setattr__(self, name, np.ascontiguousarray(getattr(self, name), dtype=float))
        if self.cos.ndim != 1 or self.cos.shape != self.sin.shape:
            raise ValueError("cos and sin must be vectors of the same length")
        if not self.period_ms > 0:
            raise ValueError("the period must be positive")

    @property
    def omega(self) -> float:
        """rad/ms"""
        return 2.0 * math.pi / self.period_ms

    @classmethod
    def fit(cls, period_ms: float, z: np.ndarray, harmonics: int) -> PhaseResponse:
        """The first `harmonics` terms of the series through `z`, sampled evenly over [0, 2 pi) from theta = 0."""
        n = len(z)
        if not 1 <= harmonics < n / 2:
            raise ValueError(f"{n} samples carry fewer than {harmonics} harmonics")
        f = np.fft.rfft(z) / n
        return cls(period_ms, float(f[0].real), 2.0 * f[1:harmonics + 1].real, -2.0 * f[1:harmonics + 1].imag)

    def evaluate(self, theta: np.ndarray) -> np.ndarray:
        """Rows Z, Z', Z'' at each phase."""
        return _series_many(np.atleast_1d(np.asarray(theta, dtype=float)), self.mean, self.cos, self.sin)
