"""Subthalamic nucleus cells (Otsuka et al. 2004 model as printed in Table 5).

Cm dv/dt = -INa - IK - Ia - IL - IT - ICaK - Il - Isyn + Idbs; dx/dt = (x_inf - x)/tau_x;
d[Ca]i/dt = -5.18e-6 (IL + IT) - 2e-3 [Ca]i.

Table 5 prints r_inf (ICaK) and d2_inf (IL) as functions of vSTN although §2.3 calls ICaK
calcium-dependent. ``ca_gates`` picks the reading:
"voltage" = Table 5 literally; "calcium" = the same constants applied to [Ca]i with the
half-point sign that makes them activation/inactivation in uM (our reading, the default).
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from .params import CM, STN

# INa, Table 5
def m_inf(v): return expit((v + 40.0) / 8.0)
def tau_m(v): return 0.2 + 3.0 * expit(-(v + 53.0) / 0.7)
def h_inf(v): return expit(-(v + 45.5) / 6.4)
def tau_h(v): return 24.5 / (np.exp((v + 50.0) / 15.0) + np.exp(-(v + 50.0) / 16.0))
# IK, Table 5
def n_inf(v): return expit((v + 41.0) / 14.0)
def tau_n(v): return 11.0 / (np.exp((v + 40.0) / 40.0) + np.exp(-(v + 40.0) / 50.0))
# Ia, Table 5
def a_inf(v): return expit((v + 45.0) / 14.7)
def tau_a(v): return 1.0 + expit(-(v + 40.0) / 0.5)
def b_inf(v): return expit(-(v + 90.0) / 7.5)
def tau_b(v): return 200.0 / (np.exp((v + 60.0) / 30.0) + np.exp(-(v + 40.0) / 10.0))
# IT, Table 5
def p_inf(v): return expit((v + 56.0) / 6.7)
def tau_p(v): return 5.0 + 0.33 / (np.exp((v + 27.0) / 10.0) + np.exp(-(v + 102.0) / 15.0))
def q_inf(v): return expit(-(v + 85.0) / 5.8)
def tau_q(v): return 400.0 / (np.exp((v + 50.0) / 15.0) + np.exp(-(v + 50.0) / 16.0))
# IL, Table 5
def c_inf(v): return expit((v + 30.6) / 5.0)
def tau_c(v): return 45.0 + 10.0 / (np.exp((v + 27.0) / 20.0) + np.exp(-(v + 50.0) / 15.0))
def d1_inf(v): return expit(-(v + 60.0) / 7.5)
def tau_d1(v): return 400.0 + 500.0 / (np.exp((v + 40.0) / 15.0) + np.exp(-(v + 20.0) / 20.0))


def d2_inf(v, ca, ca_gates: str):
    """d2 gate of IL: Table 5 1/(1+exp((vSTN+0.1)/0.02)); 'calcium' reading 1/(1+exp(([Ca]i-0.1)/0.02))."""
    if ca_gates == "voltage":
        return expit(-(v + 0.1) / 0.02)
    return expit(-(ca - 0.1) / 0.02)


def r_inf(v, ca, ca_gates: str):
    """r gate of ICaK: Table 5 1/(1+exp(-(vSTN+0.17)/0.08)); 'calcium' reading 1/(1+exp(-([Ca]i-0.17)/0.08))."""
    if ca_gates == "voltage":
        return expit((v + 0.17) / 0.08)
    return expit((ca - 0.17) / 0.08)


def e_ca(ca):
    """Table 5: 12.84 ln([Ca]o/[Ca]i) (natural log: our reading; the base is not printed)."""
    return STN["eca_k"] * np.log(STN["ca_o"] / np.maximum(ca, 1e-9))


_GATES = ("m", "h", "n", "a", "b", "p", "q", "c", "d1")


def init_state(v: np.ndarray, ca_gates: str) -> dict[str, np.ndarray]:
    """Gates at steady state for v, [Ca]i = 0.005 (Table 5; starting at steady state is our choice)."""
    ca = np.full_like(v, STN["ca_i0"])
    st = {"v": v.copy(), "ca": ca}
    for g in _GATES:
        st[g] = globals()[f"{g}_inf"](v)
    st["d2"] = d2_inf(v, ca, ca_gates)
    st["r"] = r_inf(v, ca, ca_gates)
    return st


def currents(st: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    v = st["v"]
    eca = e_ca(st["ca"])
    return {
        "na": STN["gNa"] * st["m"] ** 3 * st["h"] * (v - STN["ENa"]),
        "k": STN["gK"] * st["n"] ** 4 * (v - STN["EK"]),
        "a": STN["ga"] * st["a"] ** 2 * st["b"] * (v - STN["Ea"]),
        "L": STN["gL"] * st["c"] ** 2 * st["d1"] * st["d2"] * (v - eca),
        "T": STN["gT"] * st["p"] ** 2 * st["q"] * (v - eca),
        "cak": STN["gCaK"] * st["r"] ** 2 * (v - STN["ECaK"]),
        "l": STN["gl"] * (v - STN["El"]),
    }


def advance(st: dict[str, np.ndarray], i_syn: np.ndarray, i_ext: np.ndarray, dt: float, ca_gates: str) -> None:
    """One forward-Euler step in place. i_ext is the DBS current (+Idbs)."""
    v, ca = st["v"], st["ca"]
    cur = currents(st)
    i_ion = cur["na"] + cur["k"] + cur["a"] + cur["L"] + cur["T"] + cur["cak"] + cur["l"]
    st["m"] = st["m"] + dt * (m_inf(v) - st["m"]) / tau_m(v)
    st["h"] = st["h"] + dt * (h_inf(v) - st["h"]) / tau_h(v)
    st["n"] = st["n"] + dt * (n_inf(v) - st["n"]) / tau_n(v)
    st["a"] = st["a"] + dt * (a_inf(v) - st["a"]) / tau_a(v)
    st["b"] = st["b"] + dt * (b_inf(v) - st["b"]) / tau_b(v)
    st["p"] = st["p"] + dt * (p_inf(v) - st["p"]) / tau_p(v)
    st["q"] = st["q"] + dt * (q_inf(v) - st["q"]) / tau_q(v)
    st["c"] = st["c"] + dt * (c_inf(v) - st["c"]) / tau_c(v)
    st["d1"] = st["d1"] + dt * (d1_inf(v) - st["d1"]) / tau_d1(v)
    st["d2"] = st["d2"] + dt * (d2_inf(v, ca, ca_gates) - st["d2"]) / STN["tau_d2"]
    st["r"] = st["r"] + dt * (r_inf(v, ca, ca_gates) - st["r"]) / STN["tau_r"]
    st["ca"] = ca + dt * (STN["ca_in"] * (cur["L"] + cur["T"]) - STN["ca_decay"] * ca)
    st["v"] = v + dt * (-i_ion - i_syn + i_ext) / CM
