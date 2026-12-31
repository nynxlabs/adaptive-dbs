"""A 2 pi-periodic phase response curve held as a Fourier series, with its derivatives.

Plants compute curves and controllers read them; both import this module, never each other.
Units: Z is phase per unit stimulus time, e.g. rad/mV when the stimulus is in mV/ms.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FourierPRC:
    """Z(theta) = a[0] + sum_k a[k] cos(k theta) + b[k] sin(k theta); `b[0]` is unused."""

    a: np.ndarray
    b: np.ndarray

    @classmethod
    def from_samples(cls, z: np.ndarray, harmonics: int) -> FourierPRC:
        """From samples at theta = 2 pi j / len(z), keeping the first `harmonics` sine and cosine terms."""
        if len(z) <= 2 * harmonics:
            raise ValueError(f"{len(z)} samples can't give {harmonics} harmonics")
        c = np.fft.rfft(z)[: harmonics + 1] / len(z)
        a, b = 2 * c.real, -2 * c.imag
        a[0], b[0] = c[0].real, 0.0
        return cls(a, b)

    def __call__(self, theta, deriv: int = 0) -> np.ndarray:
        """Z, or its `deriv`-th derivative, at `theta` (rad)."""
        theta = np.asarray(theta, dtype=float)
        k = np.arange(len(self.a))
        # d/dtheta of (a cos + b sin) is k (b cos - a sin): a quarter turn per derivative
        c = (self.a - 1j * self.b) * (1j * k) ** deriv
        flat = theta.reshape(-1)
        out = np.empty(flat.size)
        for i in range(0, flat.size, 4096):  # blocks keep the phase matrix small
            out[i:i + 4096] = (np.exp(1j * np.outer(flat[i:i + 4096], k)) @ c).real
        return out.reshape(theta.shape)

    def table(self, n: int = 8192) -> np.ndarray:
        """Z, Z', Z'', Z''' at theta = 2 pi j / n (rows), for `lookup`."""
        theta = 2 * np.pi * np.arange(n) / n
        return np.stack([self(theta, d) for d in range(4)])
