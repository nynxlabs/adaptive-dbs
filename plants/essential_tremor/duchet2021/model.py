"""Eq. 1 of Duchet et al. 2021: two populations with additive white noise, any number of runs side by side.

States are arrays whose last axis is (E, I). Times are in seconds.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import root
from scipy.special import expit

from .params import WCParams


def drift(p: WCParams, x: np.ndarray) -> np.ndarray:
    """dX/dt without noise, per second. f(x) = 1/(1 + exp(-beta (x - 1)))."""
    E, I = x[..., 0], x[..., 1]
    return np.stack([-E + expit(p.beta * (p.eta_E + p.w_EE * E - p.w_IE * I - 1.0)),
                     -I + expit(p.beta * (p.eta_I + p.w_EI * E - 1.0))], -1) / p.nu_s


def jacobian(p: WCParams, x: np.ndarray) -> np.ndarray:
    """Jacobian of `drift` at one state (2,)."""
    fE = expit(p.beta * (p.eta_E + p.w_EE * x[0] - p.w_IE * x[1] - 1.0))
    fI = expit(p.beta * (p.eta_I + p.w_EI * x[0] - 1.0))
    dE, dI = p.beta * fE * (1 - fE), p.beta * fI * (1 - fI)
    return np.array([[-1.0 + dE * p.w_EE, -dE * p.w_IE], [dI * p.w_EI, -1.0]]) / p.nu_s


def fixed_point(p: WCParams, guess=(0.5, 0.5)) -> np.ndarray:
    """The fixed point reached from `guess`. The model can have several: check you got the one you want."""
    sol = root(lambda x: drift(p, x) * p.nu_s, guess, jac=lambda x: jacobian(p, x) * p.nu_s, tol=1e-14)
    if np.abs(drift(p, sol.x) * p.nu_s).max() > 1e-10:
        raise ValueError(f"no fixed point found from {tuple(guess)}")
    return sol.x


def advance(p: WCParams, x: np.ndarray, dt_s: float, rng: np.random.Generator | None) -> np.ndarray:
    """One Euler-Maruyama step (section 3.2 names the method). `rng=None` leaves the noise out."""
    out = x + dt_s * drift(p, x)
    return out if rng is None else out + p.zeta * np.sqrt(dt_s) * rng.standard_normal(x.shape)


def simulate(p: WCParams, start: np.ndarray, steps: int, dt_s: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """(steps + 1, ..., 2): the states from `start` (..., 2) on."""
    out = np.empty((steps + 1, *np.shape(start)))
    out[0] = start
    for k in range(steps):
        out[k + 1] = advance(p, out[k], dt_s, rng)
    return out
