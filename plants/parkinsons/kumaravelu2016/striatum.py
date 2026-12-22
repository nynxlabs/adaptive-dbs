"""Striatal medium spiny neurons (dStr and idStr share this model), §2.2 and Table 6.

Cm dv/dt = -Il - IK - INa - Im - Igaba - Icostr; dx/dt = alpha_x (1 - x) - beta_x x.
The collateral GABA gate dS/dt = 2(1 + tanh(v/4))(1 - S) - S/tau_i (Table 6) lives here
too because it is driven by the presynaptic MSN's own voltage (our reading; the paper does not say).
"""
from __future__ import annotations

import numpy as np

from .params import CM, MSN, STR_GABA


def _xexp(x: np.ndarray, k: float) -> np.ndarray:
    """x / (1 - exp(-x/k)), with its limit k at x = 0 (Table 6 rates; our choice)."""
    x = np.asarray(x, dtype=float)
    return np.divide(x, -np.expm1(-x / k), out=np.full(x.shape, float(k)), where=x != 0)


# INa, Table 6
def alpha_m(v): return 0.32 * _xexp(v + 54.0, 4.0)          # 0.32 (54+v)/(1 - exp((-v-54)/4))
def beta_m(v): return 0.28 * _xexp(-(v + 27.0), 5.0)        # 0.28 (v+27)/(exp((v+27)/5) - 1)
def alpha_h(v): return 0.128 * np.exp((-v - 50.0) / 18.0)
def beta_h(v): return 4.0 / (1.0 + np.exp((-v - 27.0) / 5.0))
# IK, Table 6
def alpha_n(v): return 0.032 * _xexp(v + 52.0, 5.0)         # 0.032 (52+v)/(1 - exp((-v-52)/5))
def beta_n(v): return 0.5 * np.exp((-v - 57.0) / 40.0)
# Im, Table 6
def alpha_p(v): return 3.209e-4 * _xexp(v + 30.0, 9.0)      # 3.209e-4 (30+v)/(1 - exp((-v-30)/9))
def beta_p(v): return 3.209e-4 * _xexp(-(v + 30.0), 9.0)    # -3.209e-4 (30+v)/(1 - exp((v+30)/9))
# collateral GABA gate, Table 6
def g_gaba(v): return 2.0 * (1.0 + np.tanh(v / 4.0))


def _steady(alpha, beta, v):
    a, b = alpha(v), beta(v)
    return a / (a + b)


def init_state(v: np.ndarray) -> dict[str, np.ndarray]:
    """Gates at steady state for v (our choice; the paper gives no values); GABA gate 0."""
    return {
        "v": v.copy(),
        "m": _steady(alpha_m, beta_m, v),
        "h": _steady(alpha_h, beta_h, v),
        "n": _steady(alpha_n, beta_n, v),
        "p": _steady(alpha_p, beta_p, v),
        "s_gaba": np.zeros_like(v),
    }


def advance(st: dict[str, np.ndarray], gm: float, i_syn: np.ndarray, dt: float) -> None:
    """One forward-Euler step in place. gm: M-current conductance of the state (Table 11)."""
    v, m, h, n, p = st["v"], st["m"], st["h"], st["n"], st["p"]
    i_ion = (
        MSN["gl"] * (v - MSN["El"])
        + MSN["gNa"] * m**3 * h * (v - MSN["ENa"])
        + MSN["gK"] * n**4 * (v - MSN["EK"])
        + gm * p * (v - MSN["Em"])
    )
    st["m"] = m + dt * (alpha_m(v) * (1.0 - m) - beta_m(v) * m)
    st["h"] = h + dt * (alpha_h(v) * (1.0 - h) - beta_h(v) * h)
    st["n"] = n + dt * (alpha_n(v) * (1.0 - n) - beta_n(v) * n)
    st["p"] = p + dt * (alpha_p(v) * (1.0 - p) - beta_p(v) * p)
    s = st["s_gaba"]
    st["s_gaba"] = s + dt * (g_gaba(v) * (1.0 - s) - s / STR_GABA["tau_i"])
    st["v"] = v + dt * (-i_ion - i_syn) / CM
