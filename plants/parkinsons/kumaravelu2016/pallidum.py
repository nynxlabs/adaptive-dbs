"""GPe and GPi cells (same ionic model, Tables 3-4).

Cm dv/dt = -Il - IK - INa - IT - ICa - Iahp - Isyn + Iapp; dn/dt = 0.1 (n_inf - n)/tau_n;
dh/dt = 0.05 (h_inf - h)/tau_h; dr/dt = (r_inf - r)/tau_r; dCA/dt = 1e-4 (-ICa - IT - 15 CA).
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from .params import CM, GP

def m_inf(v): return expit((v + 37.0) / 10.0)                 # INa, Table 3
def h_inf(v): return expit(-(v + 58.0) / 12.0)                # INa, Table 3
def tau_h(v): return 0.05 + 0.27 * expit(-(v + 40.0) / 12.0)  # INa, Table 3: 0.05 + 0.27/(1+exp(-(v+40)/-12))
def n_inf(v): return expit((v + 50.0) / 14.0)                 # IK, Table 3
def tau_n(v): return 0.05 + 0.27 * expit(-(v + 40.0) / 12.0)  # IK, Table 3
def a_inf(v): return expit((v + 57.0) / 2.0)                  # IT, Table 3
def r_inf(v): return expit(-(v + 70.0) / 2.0)                 # IT, Table 3
def s_inf(v): return expit((v + 35.0) / 2.0)                  # ICa, Table 3


def init_state(v: np.ndarray) -> dict[str, np.ndarray]:
    """Gates at steady state for v; CA = 0 (our choice; the paper gives no value)."""
    return {"v": v.copy(), "h": h_inf(v), "n": n_inf(v), "r": r_inf(v), "ca": np.zeros_like(v)}


def currents(st: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    v, ca = st["v"], st["ca"]
    return {
        "l": GP["gl"] * (v - GP["El"]),
        "k": GP["gK"] * st["n"] ** 4 * (v - GP["EK"]),
        "na": GP["gNa"] * m_inf(v) ** 3 * st["h"] * (v - GP["ENa"]),
        "T": GP["gT"] * a_inf(v) ** 3 * st["r"] * (v - GP["ET"]),
        "ca": GP["gCa"] * s_inf(v) ** 2 * (v - GP["ECa"]),
        "ahp": GP["gahp"] * (v - GP["Eahp"]) * ca / (ca + GP["k1"]),
    }


def advance(st: dict[str, np.ndarray], i_syn: np.ndarray, i_app: float, dt: float) -> None:
    """One forward-Euler step in place."""
    v, ca = st["v"], st["ca"]
    cur = currents(st)
    i_ion = cur["l"] + cur["k"] + cur["na"] + cur["T"] + cur["ca"] + cur["ahp"]
    st["n"] = st["n"] + dt * GP["phi_n"] * (n_inf(v) - st["n"]) / tau_n(v)
    st["h"] = st["h"] + dt * GP["phi_h"] * (h_inf(v) - st["h"]) / tau_h(v)
    st["r"] = st["r"] + dt * (r_inf(v) - st["r"]) / GP["tau_r"]
    st["ca"] = ca + dt * GP["ca_eps"] * (-cur["ca"] - cur["T"] - GP["ca_kca"] * ca)
    st["v"] = v + dt * (-i_ion - i_syn + i_app) / CM
