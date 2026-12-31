"""The reduced Hodgkin-Huxley neuron (Appendix), its limit cycle and its phase response curve.

The response curve Z = d theta / d V solves the adjoint equation p' = -J(t)^T p on the limit cycle, scaled so that
p . (V', n') = omega. That is the Z of Eq. 1, with theta in radians and u in mV/ms.
"""
from __future__ import annotations

from dataclasses import astuple, dataclass
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

from adapters.fourier_prc import FourierPRC

from .params import HARMONICS, Neuron


@njit(cache=True)
def _x_over_1mexp(x):
    """x / (1 - exp(-x)), with its limit at 0."""
    return 1 + x / 2 + x * x / 12 if abs(x) < 1e-4 else x / (1 - np.exp(-x))


@njit(cache=True)
def rhs(V, n, p):
    """(V', n') of one uncoupled neuron (Appendix, Eq. 16 and the rates below it). `p` = astuple(Neuron). Real or complex arguments."""
    VNa, VK, VL, gNa, gK, gL, C, Ib = p
    am = _x_over_1mexp((V + 40) / 10)               # 0.1 (V+40) / (1 - exp(-(V+40)/10))
    bm = 4 * np.exp(-(V + 65) / 18)
    an = 0.1 * _x_over_1mexp((V + 55) / 10)         # 0.01 (V+55) / (1 - exp(-(V+55)/10))
    bn = 0.125 * np.exp(-(V + 65) / 80)
    m = am / (am + bm)
    dV = (Ib - gNa * m * m * m * (0.8 - n) * (V - VNa) - gK * n * n * n * n * (V - VK) - gL * (V - VL)) / C
    return dV, an * (1 - n) - bn * n


def jacobian(V: float, n: float, p: tuple) -> np.ndarray:
    """d(V', n')/d(V, n), by complex step (exact to round-off)."""
    h = 1e-30
    a, b = rhs(complex(V, h), complex(n, 0), p), rhs(complex(V, 0), complex(n, h), p)
    return np.array([[a[0].imag, b[0].imag], [a[1].imag, b[1].imag]]) / h


@dataclass(frozen=True)
class LimitCycle:
    """`V`, `n`, `Z` at theta = 2 pi j / len(V). theta = 0 is the spike."""

    period_ms: float
    V: np.ndarray
    n: np.ndarray
    Z: np.ndarray

    @property
    def omega(self) -> float:
        return 2 * np.pi / self.period_ms

    def prc(self, harmonics: int = HARMONICS) -> FourierPRC:
        return FourierPRC.from_samples(self.Z, harmonics)

    def state(self, theta: float) -> tuple[float, float]:
        """(V, n) at phase `theta`."""
        g = 2 * np.pi * np.arange(len(self.V)) / len(self.V)
        return tuple(float(np.interp(theta % (2 * np.pi), g, x, period=2 * np.pi)) for x in (self.V, self.n))


@lru_cache(maxsize=8)
def limit_cycle(neuron: Neuron = Neuron(), phase_zero: str = "peak", samples: int = 4096) -> LimitCycle:
    """The stable cycle. `phase_zero`: "peak" (voltage maximum) or a voltage in mV as a string, e.g. "-30" (upward crossing)."""
    p = astuple(neuron)
    tol = dict(method="DOP853", rtol=1e-11, atol=1e-12)

    def f(t, y):
        return rhs(y[0], y[1], p)

    if phase_zero == "peak":
        def event(t, y):
            return rhs(y[0], y[1], p)[0] if y[0] > -20 else -1.0
        event.direction = -1
    else:
        level = float(phase_zero)

        def event(t, y):
            return y[0] - level
        event.direction = 1
    run = solve_ivp(f, (0, 400), (-20.0, 0.4), events=event, **tol)
    if len(run.t_events[0]) < 3:
        raise RuntimeError("the neuron doesn't fire periodically")
    T, y0 = float(np.diff(run.t_events[0])[-1]), run.y_events[0][-1]
    orbit = solve_ivp(f, (0, T), y0, dense_output=True, **tol).sol

    # backwards in time the adjoint settles on its periodic solution
    def adjoint(s, q):
        return jacobian(*orbit(-s % T), p).T @ q

    q0 = np.array([1.0, 0.0])
    for _ in range(4):
        back = solve_ivp(adjoint, (0, T), q0, dense_output=True, method="DOP853", rtol=1e-10, atol=1e-13)
        q0 = back.y[:, -1] / np.linalg.norm(back.y[:, -1])
    t = T * np.arange(samples) / samples
    y = orbit(t)
    q = back.sol((T - t) % T)
    F = np.array(rhs_grid(y[0], y[1], p))
    Z = q[0] * (2 * np.pi / T) / (q * F).sum(axis=0)
    return LimitCycle(T, y[0], y[1], Z)


@njit(cache=True)
def rhs_grid(V, n, p):
    dV, dn = np.empty_like(V), np.empty_like(n)
    for i in range(V.size):
        dV[i], dn[i] = rhs(V[i], n[i], p)
    return dV, dn
