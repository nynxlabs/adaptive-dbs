"""The two neurons of the paper's Supplementary Appendix, their unforced cycle and its phase response curve.

`rhs(model, state)` works on scalars and arrays. States: (V, n, m, h) for "full", (V, n) for "reduced".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

from adapters.phase_response import PhaseResponse

from .params import C, G_K, G_L, G_NA, H_PLUS_N, HARMONICS, I_B, SPIKE_MV, V_K, V_L, V_NA


@njit(cache=True)
def _exprel(x):
    """x / (1 - exp(-x)), 1 + x/2 near 0 (the limit; the nudge keeps it off 0/0)."""
    x = x + (np.abs(x) < 1e-7) * 1e-7
    return x / -np.expm1(-x)


@njit(cache=True)
def n_rates(v):
    return 0.1 * _exprel((v + 55.0) / 10.0), 0.125 * np.exp(-(v + 65.0) / 80.0)


@njit(cache=True)
def m_rates(v):
    return _exprel((v + 40.0) / 10.0), 4.0 * np.exp(-(v + 65.0) / 18.0)


@njit(cache=True)
def h_rates(v):
    return 0.07 * np.exp(-(v + 65.0) / 20.0), 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))


@njit(cache=True)
def full(v, n, m, h, i_b):
    an, bn = n_rates(v)
    am, bm = m_rates(v)
    ah, bh = h_rates(v)
    dv = (i_b - G_NA * m**3 * h * (v - V_NA) - G_K * n**4 * (v - V_K) - G_L * (v - V_L)) / C
    return dv, an * (1.0 - n) - bn * n, am * (1.0 - m) - bm * m, ah * (1.0 - h) - bh * h


@njit(cache=True)
def reduced(v, n, i_b):
    an, bn = n_rates(v)
    am, bm = m_rates(v)
    m = am / (am + bm)
    dv = (i_b - G_NA * m**3 * (H_PLUS_N - n) * (v - V_NA) - G_K * n**4 * (v - V_K) - G_L * (v - V_L)) / C
    return dv, an * (1.0 - n) - bn * n


MODELS = {"full": full, "reduced": reduced}
STATES = {"full": ("V", "n", "m", "h"), "reduced": ("V", "n")}


@dataclass(frozen=True)
class Cycle:
    """The unforced periodic orbit, from voltage peak to voltage peak.

    `states` is (samples, variables), evenly spaced over [0, period); `response` is dtheta/dV along it (rad/mV)
    with dtheta/dt = 2 pi / period, before any Fourier truncation. Input u enters dV/dt as u/C.
    """

    model: str
    i_b: float
    period_ms: float
    states: np.ndarray
    response: np.ndarray

    @property
    def peak(self) -> np.ndarray:
        """The state at theta = 0."""
        return self.states[0]

    def phase_response(self, harmonics: int | None = None) -> PhaseResponse:
        """Z(theta) in rad/ms per uA/cm^2, cut to the paper's number of Fourier terms unless told otherwise."""
        return PhaseResponse.fit(self.period_ms, self.response / C, HARMONICS[self.model] if harmonics is None else harmonics)


def _jacobian(f, states: np.ndarray) -> np.ndarray:
    """d rhs_i / d x_j at every sample, by central differences."""
    out = np.empty((len(states), states.shape[1], states.shape[1]))
    for j in range(states.shape[1]):
        step = 1e-5 if j else 1e-4  # gates, mV
        hi, lo = states.copy(), states.copy()
        hi[:, j] += step
        lo[:, j] -= step
        out[:, :, j] = (np.stack(f(*hi.T), axis=1) - np.stack(f(*lo.T), axis=1)) / (2.0 * step)
    return out


def cycle(model: str, i_b: float = I_B, samples: int = 4096, settle_ms: float = 600.0) -> Cycle:
    """Settle onto the periodic orbit, then solve the adjoint equation dQ/dt = -J^T Q along it, with Q . dx/dt = omega."""
    law = MODELS[model]

    def f(*x):
        return law(*x, i_b)

    def rhs(t, x):
        return f(*x)

    def peak(t, x):
        return f(*x)[0] if x[0] > SPIKE_MV else -1.0

    # dV/dt falls through 0 at a peak; below SPIKE_MV the event function stays at -1, so small humps don't count
    peak.direction = -1.0
    kw = {"method": "DOP853", "rtol": 1e-11, "atol": 1e-12}
    start = [-20.0] + [0.4, 0.5, 0.4][: len(STATES[model]) - 1]
    settle = solve_ivp(rhs, (0.0, settle_ms), start, events=peak, **kw)
    times = settle.t_events[0]
    if len(times) < 4 or abs((times[-1] - times[-2]) - (times[-2] - times[-3])) > 1e-6:
        raise RuntimeError(f"the {model} neuron didn't settle onto a periodic orbit at I_b = {i_b}")
    period, x0 = float(times[-1] - times[-2]), settle.y_events[0][-1]

    # 2 x samples intervals: RK4 on the adjoint needs the orbit at half steps
    grid = np.linspace(0.0, period, 2 * samples + 1)
    orbit = solve_ivp(rhs, (0.0, period), x0, t_eval=grid, **kw).y.T
    a = _jacobian(f, orbit).transpose(0, 2, 1)
    h, d = period / samples, orbit.shape[1]
    q = np.empty((samples + 1, d, d))
    q[-1] = np.eye(d)
    for i in range(samples, 0, -1):  # backwards: with s = -t, dQ/ds = J^T Q
        a0, a1, a2, y = a[2 * i], a[2 * i - 1], a[2 * i - 2], q[i]
        k1 = a0 @ y
        k2 = a1 @ (y + 0.5 * h * k1)
        k3 = a1 @ (y + 0.5 * h * k2)
        k4 = a2 @ (y + h * k3)
        q[i - 1] = y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    w, vecs = np.linalg.eig(q[0])
    k = int(np.argmin(np.abs(w - 1.0)))
    if abs(w[k] - 1.0) > 1e-4:
        raise RuntimeError(f"no periodic adjoint solution (closest multiplier {w[k]})")
    end = vecs[:, k].real
    end = end * (2.0 * np.pi / period) / (end @ np.array(f(*x0)))
    return Cycle(model, float(i_b), period, orbit[:-1:2].copy(), (q[:-1] @ end)[:, 0])
