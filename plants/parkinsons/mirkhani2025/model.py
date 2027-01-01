"""Kuramoto populations under pulsed stimulation (Mirkhani et al. 2025, Eq. 1-5).

Our implementation, written from the paper and its Extended Data only. Choices marked "ours" are
listed in README.md.

`KuramotoNetwork` is the paper's full model: N noisy oscillators with Cauchy natural frequencies,
all-to-all coupling and the phase response Z(theta) = -sin(theta). Many independent copies ("lanes")
run at once, each with its own parameters. `reduced_rates` is its noise-free, infinite-N limit.

A pulse of size A (rad) is one Euler step with I = A / dt (ours), so an
oscillator at phase theta moves by -A sin(theta). We found no size in the paper, so A is always an argument.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .params import Params


def phase_response(theta):
    """Z(theta) = -sin(theta) (Methods, "Modeling framework")."""
    return -np.sin(theta)


def reduced_rates(rho, psi, *, omega0: float, gamma: float, K: float, I: float = 0.0):
    """(d rho/dt, d psi/dt) of the reduced model (Eq. 4 and 5): no noise, infinitely many
    oscillators, Cauchy frequencies of half-width gamma. rho must be above 0."""
    rho, psi = np.asarray(rho, float), np.asarray(psi, float)
    drho = -gamma * rho + 0.5 * K * rho * (1 - rho**2) + 0.5 * I * (1 - rho**2) * np.cos(psi)
    dpsi = omega0 - I / (2 * rho) * (1 + rho**2) * np.sin(psi)
    return drho, dpsi


def reduced_arc(rho, psi):
    """Amplitude response per unit impulse: the last term of Eq. 4."""
    return 0.5 * (1 - np.asarray(rho, float) ** 2) * np.cos(psi)


def reduced_prc(rho, psi):
    """Phase response per unit impulse (advance > 0): the last term of Eq. 5."""
    rho = np.asarray(rho, float)
    return -(1 + rho**2) / (2 * rho) * np.sin(psi)


def asynchronous_rho(n: int) -> float:
    """Mean of |r| for n independent, uniformly spread phases (large n): sqrt(pi / (4 n)).
    0.0627 at n = 200. A standard result, not a number from the paper."""
    return float(np.sqrt(np.pi / (4 * n)))


class KuramotoNetwork:
    """Euler-Maruyama integration of Eq. 1 on `len(params)` independent lanes.

    All lanes share N and dt. Frequencies are drawn from the Cauchy distribution and the phases
    start uniform on the circle (ours), anew at each `reset`. `order` is the order
    parameter r = rho exp(i psi) (Eq. 3) of each lane at the current time.
    """

    def __init__(self, params: Params | Sequence[Params], seed: int = 0):
        self.params = (params,) if isinstance(params, Params) else tuple(params)
        if not self.params:
            raise ValueError("need at least one parameter set")
        if len({(p.n, p.dt) for p in self.params}) != 1:
            raise ValueError("all lanes share n and dt")
        self.n, self.dt, self.lanes = self.params[0].n, self.params[0].dt, len(self.params)

        def col(name):
            return np.array([getattr(p, name) for p in self.params], float)[:, None]

        self._omega0, self._gamma, self._K, self._sd = (col(k) for k in ("omega0", "gamma", "K", "step_sd"))
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        shape = (self.lanes, self.n)
        self.omega = self._omega0 + self._gamma * self.rng.standard_cauchy(shape)
        self.theta = self.rng.uniform(-np.pi, np.pi, shape)
        self.steps = 0
        self._measure()

    def _measure(self) -> None:
        self._c, self._s = np.cos(self.theta), np.sin(self.theta)
        self.order = self._c.mean(1) + 1j * self._s.mean(1)

    @property
    def t_s(self) -> float:
        return self.steps * self.dt

    def step(self, pulse_rad: np.ndarray | float | None = None) -> np.ndarray:
        """One time step; `pulse_rad` is the pulse size per lane (0 or None: no pulse).
        Returns the new order parameter of each lane."""
        re, im = self.order.real[:, None], self.order.imag[:, None]
        # K/N sum_j sin(theta_j - theta_i) = K Im(r exp(-i theta_i))
        d = (self.omega + self._K * (im * self._c - re * self._s)) * self.dt
        d += self._sd * self.rng.standard_normal(d.shape)
        if pulse_rad is not None:
            a = np.broadcast_to(np.asarray(pulse_rad, float), (self.lanes,))
            if a.any():
                d -= a[:, None] * self._s                                          # A Z(theta)
        self.theta += d
        self.steps += 1
        self._measure()
        return self.order
