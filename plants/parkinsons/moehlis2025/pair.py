"""Pairs of identical phase oscillators under one stimulus (Eq. 1-2), and the two textbook response curves of §III."""
from __future__ import annotations

import numpy as np

from adapters.fourier_prc import FourierPRC

Z_SIN = FourierPRC(np.array([0.0, 0.0]), np.array([0.0, 0.5]))       # 0.5 sin(theta) (Fig. 2 caption)
Z_SNIPER = FourierPRC(np.array([0.3, -0.3]), np.array([0.0, 0.0]))   # 0.3 (1 - cos(theta)) (Fig. 3 caption)


def phases(prc: FourierPRC, omega: float, u: np.ndarray, dt: float, theta0) -> np.ndarray:
    """RK4 of Eq. 1 for each start in `theta0`. `u` is sampled every dt/2, so 2 n + 1 samples give n steps.

    Returns shape (n + 1, len(theta0)).
    """
    if len(u) % 2 == 0:
        raise ValueError("u needs an odd number of samples: both ends and every midpoint")
    out = [np.array(theta0, dtype=float)]

    def f(th, v):
        return omega + prc(th) * v

    for k in range(0, len(u) - 1, 2):
        th = out[-1]
        k1 = f(th, u[k])
        k2 = f(th + dt / 2 * k1, u[k + 1])
        k3 = f(th + dt / 2 * k2, u[k + 1])
        k4 = f(th + dt * k3, u[k + 2])
        out.append(th + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    return np.array(out)


def phase_difference(prc: FourierPRC, omega: float, u: np.ndarray, dt: float, phi0: float) -> np.ndarray:
    """theta2 - theta1 over the stimulus, from theta1(0) = 0 and theta2(0) = phi0 (§III)."""
    th = phases(prc, omega, u, dt, [0.0, phi0])
    return th[:, 1] - th[:, 0]
