"""The reduced model: what one pulse does to the population's amplitude and phase (Eq. 19-28, 31-35).

The order parameter is r = rho exp(i psi). A pulse of intensity I acts through each oscillator's phase
response function Z(theta) = a0/2 + sum a_m cos(m theta) + b_m sin(m theta). Both curves are rates (per
unit time while the pulse lasts), which is what the paper plots.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fourier:
    """Z(theta), Eq. 24. `a[0]` is a_1 and `b[0]` is b_1; the constant term is a0 / 2."""

    a0: float = 0.0
    a: tuple[float, ...] = ()
    b: tuple[float, ...] = ()

    def __call__(self, theta: np.ndarray) -> np.ndarray:
        out = np.full(np.shape(theta), self.a0 / 2)
        for m, c in enumerate(self.a, 1):
            if c:
                out += c * np.cos(m * theta)
        for m, c in enumerate(self.b, 1):
            if c:
                out += c * np.sin(m * theta)
        return out

    def modes(self):
        """(m, a_m, b_m) for every harmonic."""
        for i in range(max(len(self.a), len(self.b))):
            yield (i + 1, self.a[i] if i < len(self.a) else 0.0, self.b[i] if i < len(self.b) else 0.0)


def amplitude_response(rho, psi, z: Fourier, intensity: float):
    """P(rho, psi), Eq. 26: the ARC."""
    rho, psi = np.asarray(rho, float), np.asarray(psi, float)
    total = sum(rho ** (m - 1) * (a * np.sin(m * psi) - b * np.cos(m * psi)) for m, a, b in z.modes())
    return intensity / 2 * (1 - rho**2) * total


def phase_response(rho, psi, z: Fourier, intensity: float):
    """Psi(rho, psi), Eq. 27: the PRC."""
    rho, psi = np.asarray(rho, float), np.asarray(psi, float)
    total = sum(rho**m * (a * np.cos(m * psi) + b * np.sin(m * psi)) for m, a, b in z.modes())
    return intensity / 2 * (z.a0 + (1 + rho**-2.0) * total)


def reduced_rate(r, *, omega0: float, gamma: float, k: float, z: Fourier, intensity: float):
    """dr/dt, Eq. 25 (Eq. 19 for Z = -sin)."""
    r = np.asarray(r, complex)
    c = np.conj(r)
    push = z.a0 * r + sum((a + 0j) * (c ** (m - 1) + r ** (m + 1)) + 1j * b * (c ** (m - 1) - r ** (m + 1))
                          for m, a, b in z.modes())
    return (1j * omega0 - gamma) * r + k * r / 2 * (1 - np.abs(r) ** 2) + 1j * intensity / 2 * push


def steady_rho(k: float, gamma: float = 1.0) -> float:
    """Where rho settles without stimulation: sqrt(1 - 2 gamma / k) above k = 2 gamma, else 0."""
    return float(np.sqrt(1 - 2 * gamma / k)) if k > 2 * gamma else 0.0


def coupling_for(rho, gamma: float = 1.0):
    """The coupling k at which rho settles at `rho`: how the paper sets the amplitude."""
    return 2 * gamma / (1 - np.asarray(rho, float) ** 2)


def arc_multiplier(rho, m: int):
    """Fig. 6a: how the ARC of a single harmonic m scales with rho."""
    return (1 - np.asarray(rho, float) ** 2) * np.asarray(rho, float) ** (m - 1)


def prc_multiplier(rho, m: int):
    """Fig. 6b: the same for the PRC."""
    rho = np.asarray(rho, float)
    return (1 + rho**-2.0) * rho**m


def peak_rho(m: int) -> float:
    """Eq. 28: the amplitude at which harmonic m's ARC is largest."""
    return float(np.sqrt((m - 1) / (m + 1)))


def neg_gradient(curve: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """-d curve / d psi on a circle of increasing phases: the mean of the forward and backward gradients."""
    forward = (np.roll(curve, -1, -1) - curve) / np.mod(np.roll(phases, -1, -1) - phases, 2 * np.pi)
    return -(forward + np.roll(forward, 1, -1)) / 2


def arc_prc_correlation(arc: np.ndarray, prc: np.ndarray, phases: np.ndarray) -> float:
    """Pearson correlation between the ARC and the PRC's negative gradient (Eq. 35; Fig. 7, 14c)."""
    return float(np.corrcoef(arc, neg_gradient(prc, phases))[0, 1])
