"""The STN-GPe network of Dovzhenok et al. 2013 (Methods, Model Network), several lanes at once.

    C dV/dt = -I_L - I_K - I_Na - I_T - I_Ca - I_AHP - I_syn + I_app (+ I_stim in the STN)
    I_L = g_L (V - V_L)                 I_K = g_K n^4 (V - V_K)
    I_Na = g_Na m_inf(V)^3 h (V - V_Na) I_T = g_T a_inf(V)^3 b_inf(r)^2 (V - V_Ca)
    I_Ca = g_Ca s_inf(V)^2 (V - V_Ca)   I_AHP = g_AHP [Ca]/([Ca] + k_1) (V - V_K)
    d[Ca]/dt = eps (-I_Ca - I_T - k_Ca [Ca]),  dx/dt = (x_inf(V) - x)/tau_x(V) for x = n, h, r

Ten STN and ten GPe cells on a ring. GPe cell j inhibits STN cells j-1, j, j+1; STN cell j excites GPe
cell j (Methods; Fig. 1). The model has no noise, so a run depends only on its starting state.

We chose the integration, fixed-step RK4, and the starting state: each V drawn from `v0_range`, every other
variable at its steady value for that V.
"""
from __future__ import annotations

import numpy as np

from .params import CellParams, NetworkParams, SynapseParams

N = 10  # cells per nucleus (Methods, Model Network)
V, NK, H, R, CA, S = range(6)  # rows of a cell's state; S is the synapse it drives


def ring_sum(s: np.ndarray) -> np.ndarray:
    """Input to STN cell j from GPe cells j-1, j, j+1, on the ring."""
    return np.roll(s, 1, -1) + s + np.roll(s, -1, -1)


def _cell(y: np.ndarray, p: CellParams, out: SynapseParams, I_syn: np.ndarray, I_ext: np.ndarray | float) -> np.ndarray:
    v, n, h, r, ca, s = y
    I_T = p.g_T * p.a_inf(v) ** 3 * p.b_inf(r) ** 2 * (v - p.V_Ca)
    I_Ca = p.g_Ca * p.s_inf(v) ** 2 * (v - p.V_Ca)
    ionic = (p.g_L * (v - p.V_L) + p.g_K * n ** 4 * (v - p.V_K) + p.g_Na * p.m_inf(v) ** 3 * h * (v - p.V_Na)
             + I_T + I_Ca + p.g_AHP * ca / (ca + p.k_1) * (v - p.V_K))
    return np.stack([
        (-ionic - I_syn + p.I_app + I_ext) / p.C,
        (p.n_inf(v) - n) / p.tau_n(v),
        (p.h_inf(v) - h) / p.tau_h(v),
        (p.r_inf(v) - r) / p.tau_r(v),
        p.eps * (-I_Ca - I_T - p.k_Ca * ca),
        out.alpha * out.H_inf(v - out.theta) * (1.0 - s) - out.beta * s,
    ])


def _rest(v: np.ndarray, p: CellParams, out: SynapseParams) -> np.ndarray:
    """The steady state of every other variable at voltage v; calcium can't go below 0."""
    r = p.r_inf(v)
    inward = -(p.g_Ca * p.s_inf(v) ** 2 + p.g_T * p.a_inf(v) ** 3 * p.b_inf(r) ** 2) * (v - p.V_Ca)
    on = out.alpha * out.H_inf(v - out.theta)
    return np.stack([v, p.n_inf(v), p.h_inf(v), r, np.maximum(inward / p.k_Ca, 0.0), on / (on + out.beta)])


class Network:
    """`params` may hold (lanes, 1) arrays (see `NetworkParams.at`). Every lane starts from the same state,
    so lanes differ only in their parameters and stimulation."""

    def __init__(self, params: NetworkParams, seed: int, *, v0_range: tuple[float, float], dt_ms: float, lanes: int = 1):
        self.p, self.dt, self.lanes, self.n = params, float(dt_ms), lanes, 0
        v = np.random.default_rng(seed).uniform(*v0_range, size=(2, N))
        self.stn = np.repeat(_rest(v[0], params.stn, params.stn_to_gpe)[:, None], lanes, axis=1)  # (6, lanes, N)
        self.gpe = np.repeat(_rest(v[1], params.gpe, params.gpe_to_stn)[:, None], lanes, axis=1)

    @property
    def t_ms(self) -> float:
        return self.n * self.dt

    def i_syn_stn(self, stn: np.ndarray | None = None, gpe: np.ndarray | None = None) -> np.ndarray:
        """Total synaptic current into each STN cell, (lanes, N); positive is outward."""
        stn, gpe, q = self.stn if stn is None else stn, self.gpe if gpe is None else gpe, self.p.gpe_to_stn
        return q.g * (stn[V] - q.V_syn) * ring_sum(gpe[S])

    def derivatives(self, stn: np.ndarray, gpe: np.ndarray, I_stim: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        p, q = self.p, self.p.stn_to_gpe
        i_gpe = q.g * (gpe[V] - q.V_syn) * stn[S]
        return (_cell(stn, p.stn, q, self.i_syn_stn(stn, gpe), I_stim), _cell(gpe, p.gpe, p.gpe_to_stn, i_gpe, 0.0))

    def step(self, I_stim: np.ndarray | float = 0.0) -> None:
        """One RK4 step with `I_stim` ((lanes, N), added to the STN) held at its mid-step value."""
        dt, a, b = self.dt, self.stn, self.gpe
        a1, b1 = self.derivatives(a, b, I_stim)
        a2, b2 = self.derivatives(a + 0.5 * dt * a1, b + 0.5 * dt * b1, I_stim)
        a3, b3 = self.derivatives(a + 0.5 * dt * a2, b + 0.5 * dt * b2, I_stim)
        a4, b4 = self.derivatives(a + dt * a3, b + dt * b3, I_stim)
        self.stn = a + dt / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
        self.gpe = b + dt / 6.0 * (b1 + 2 * b2 + 2 * b3 + b4)
        self.n += 1
