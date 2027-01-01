"""Parameters of the STN-GPe network of Dovzhenok, Park, Worth & Rubchinsky 2013 (PLoS ONE 8:e58264).

The equations come from the paper (Methods, Model Network). It takes its cell and synapse parameters from Park,
Worth & Rubchinsky 2011, and we don't have a whole set yet (`park2011.py`). So nothing here has a default:
`CellParams` and `SynapseParams` list what the equations need, gating functions included. The network size and
wiring live in `model.py`.

Times are in ms and voltages in mV, as in Fig. 4. Conductances and currents only have to agree with each other and with C.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

Array = np.ndarray
Fn = Callable[[Array], Array]


@dataclass(frozen=True)
class CellParams:
    """One cell type. STN and GPe share the equations and differ in these (Methods, Model Network)."""

    C: float
    g_L: float
    V_L: float
    g_K: float
    V_K: float     # also the reversal of I_AHP
    g_Na: float
    V_Na: float
    g_T: float
    g_Ca: float
    V_Ca: float    # reversal of I_T and I_Ca
    g_AHP: float
    k_1: float     # [Ca] at which I_AHP is half on
    eps: float     # rate of the calcium equation
    k_Ca: float    # calcium removal
    I_app: float | Array   # the paper varies the GPe's
    # instantaneous activations, functions of V
    m_inf: Fn
    a_inf: Fn
    s_inf: Fn
    # I_T's inactivation enters as b_inf(r)^2, a function of the gate r
    b_inf: Fn
    # slow gates: dx/dt = (x_inf(V) - x) / tau_x(V)
    n_inf: Fn
    h_inf: Fn
    r_inf: Fn
    tau_n: Fn
    tau_h: Fn
    tau_r: Fn


@dataclass(frozen=True)
class SynapseParams:
    """One pathway: I_syn = g (V - V_syn) sum_j s_j, ds_j/dt = alpha H_inf(V_pre - theta)(1 - s_j) - beta s_j."""

    g: float | Array
    V_syn: float
    alpha: float
    beta: float
    theta: float
    H_inf: Fn


@dataclass(frozen=True)
class NetworkParams:
    """`source` says where the values come from. The panels refuse made-up ones by it; nothing else checks it."""

    stn: CellParams
    gpe: CellParams
    gpe_to_stn: SynapseParams   # its g is the paper's g_syn
    stn_to_gpe: SynapseParams
    source: str

    def at(self, g_syn: float | Array, I_app: float | Array) -> NetworkParams:
        """This network at one point (or one point per lane, shape (lanes, 1)) of the paper's plane: g_syn is
        the GPe to STN strength, I_app the current into the GPe (Methods, Network's Dynamics)."""
        return replace(self, gpe=replace(self.gpe, I_app=I_app), gpe_to_stn=replace(self.gpe_to_stn, g=g_syn))
