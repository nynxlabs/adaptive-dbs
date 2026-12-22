"""Thalamic cells (§2.5, Table 2).

Cm dv/dt = -Il - IK - INa - IT - Igith + Iappth; dh/dt = (h_inf - h)/tau_h; dr/dt = (r_inf - r)/tau_r.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from .params import CM, TH

def m_inf(v): return expit((v + 37.0) / 7.0)                      # INa, Table 2
def h_inf(v): return expit(-(v + 41.0) / 4.0)                     # INa, Table 2
def a_h(v): return 0.128 * np.exp(-(v + 46.0) / 18.0)             # INa, Table 2
def b_h(v): return 4.0 * expit((v + 23.0) / 5.0)                  # INa, Table 2: 4/(1+exp(-(v+23)/5))
def tau_h(v): return 1.0 / (a_h(v) + b_h(v))                      # INa, Table 2
def p_inf(v): return expit((v + 60.0) / 6.2)                      # IT, Table 2
def r_inf(v): return expit(-(v + 84.0) / 4.0)                     # IT, Table 2
def tau_r(v): return 0.15 * (28.0 + np.exp(-(v + 25.0) / 10.5))   # IT, Table 2


def init_state(v: np.ndarray) -> dict[str, np.ndarray]:
    """Gates at steady state for v (our choice; the paper gives no values)."""
    return {"v": v.copy(), "h": h_inf(v), "r": r_inf(v)}


def currents(st: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    v, h = st["v"], st["h"]
    return {
        "l": TH["gl"] * (v - TH["El"]),
        "na": TH["gNa"] * m_inf(v) ** 3 * h * (v - TH["ENa"]),
        "k": TH["gK"] * (0.75 * (1.0 - h)) ** 4 * (v - TH["EK"]),
        "T": TH["gT"] * p_inf(v) ** 2 * st["r"] * (v - TH["ET"]),
    }


def advance(st: dict[str, np.ndarray], i_syn: np.ndarray, i_app: float, dt: float) -> None:
    """One forward-Euler step in place."""
    v = st["v"]
    cur = currents(st)
    i_ion = cur["l"] + cur["na"] + cur["k"] + cur["T"]
    st["h"] = st["h"] + dt * (h_inf(v) - st["h"]) / tau_h(v)
    st["r"] = st["r"] + dt * (r_inf(v) - st["r"]) / tau_r(v)
    st["v"] = v + dt * (-i_ion - i_syn + i_app) / CM
