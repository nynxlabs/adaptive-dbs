"""The closed loop Q(z) = STN(z) / (1 + GPe(z) STN(z)) (Holt & Netoff 2014, § 2.2.2).

Polynomials are arrays of coefficients in rising powers of z^-1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import polynomial as P
from scipy.signal import lfilter

from .params import SAMPLE_MS, State, Term


def term_tf(term: Term, extra_delay: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(numerator, denominator) of one damped wave: its z-transform."""
    g, c = term.gamma, np.cos(term.omega)
    num = np.array([0.0, g * np.sin(term.omega)]) if term.kind == "sin" else np.array([1.0, -g * c])
    return np.concatenate((np.zeros(term.delay + extra_delay), term.amplitude * num)), np.array([1.0, -2 * g * c, g**2])


def path_tf(terms: tuple[Term, ...], extra_delay: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(numerator, denominator) of a path: the sum of its waves."""
    num, den = np.zeros(1), np.ones(1)
    for term in terms:
        n, d = term_tf(term, extra_delay)
        num, den = P.polyadd(P.polymul(num, d), P.polymul(n, den)), P.polymul(den, d)
    return num, den


@dataclass(frozen=True)
class ClosedLoop:
    """A ratio num/den of polynomials in z^-1, one sample every `sample_ms`."""

    num: np.ndarray
    den: np.ndarray
    sample_ms: float = SAMPLE_MS

    def poles(self) -> np.ndarray:
        """Poles in the z plane. The loop is stable when all are inside the unit circle."""
        return np.roots(self.den)

    def response(self, hz: np.ndarray) -> np.ndarray:
        """Complex gain at each frequency (Hz)."""
        zinv = np.exp(-2j * np.pi * np.asarray(hz, dtype=float) * self.sample_ms / 1000.0)
        return P.polyval(zinv, self.num) / P.polyval(zinv, self.den)

    def resonance(self, hi_hz: float = 100.0, step_hz: float = 0.01) -> tuple[float, float]:
        """(Hz, gain) of the highest peak between 0 and hi_hz, the ends left out. NaNs if there's none."""
        hz = np.arange(0.0, hi_hz + step_hz / 2, step_hz)
        mag = np.abs(self.response(hz))
        peaks = np.flatnonzero((mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:])) + 1
        if not len(peaks):
            return float("nan"), float("nan")
        k = peaks[np.argmax(mag[peaks])]
        return float(hz[k]), float(mag[k])

    def dominant_pole(self) -> tuple[float, float]:
        """(radius, Hz) of the oscillating pole with the largest radius."""
        z = self.poles()
        z = z[z.imag > 1e-9]
        k = np.argmax(np.abs(z))
        return float(abs(z[k])), float(np.angle(z[k]) / (2 * np.pi) * 1000.0 / self.sample_ms)

    def respond(self, u: np.ndarray) -> np.ndarray:
        """The loop's output for an input series, one value per sample, from rest."""
        return lfilter(self.num, self.den, u)


def build_loop(state: State, *, gpe_gain: float = 1.0, extra_delay: int = 0, stn_extra_delay: int = 0) -> ClosedLoop:
    """Close the loop. `gpe_gain` scales the GPe's response, and `extra_delay` (samples) makes it start later (§ 2.3.2).
    `stn_extra_delay` does the same for the STN's response."""
    ns, ds = path_tf(state.stn, stn_extra_delay)
    ng, dg = path_tf(state.gpe, extra_delay)
    return ClosedLoop(num=P.polymul(ns, dg), den=P.polyadd(P.polymul(ds, dg), gpe_gain * P.polymul(ns, ng)))
