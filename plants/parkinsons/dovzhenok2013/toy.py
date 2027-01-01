"""Made-up parameters for tests and timing. **They model nothing.**

We don't have a whole parameter set yet, so the code is tested on invented ones. These are round numbers chosen
to keep the equations finite and active. They come from no paper, and no result may use them: the panels
refuse them.
"""
from __future__ import annotations

import numpy as np

from .params import CellParams, NetworkParams, SynapseParams

SOURCE = "toy"


def _up(mid: float, width: float):
    return lambda x: 1.0 / (1.0 + np.exp(-(x - mid) / width))


def _const(value: float):
    return lambda x: np.full_like(x, value)


def _cell(I_app: float) -> CellParams:
    return CellParams(
        C=1.0, g_L=1.0, V_L=-50.0, g_K=20.0, V_K=-100.0, g_Na=20.0, V_Na=50.0, g_T=1.0, g_Ca=1.0, V_Ca=100.0,
        g_AHP=1.0, k_1=10.0, eps=0.001, k_Ca=10.0, I_app=I_app,
        m_inf=_up(-30.0, 10.0), a_inf=_up(-60.0, 10.0), s_inf=_up(-30.0, 10.0), b_inf=_up(0.5, 0.1),
        n_inf=_up(-30.0, 10.0), h_inf=_up(-50.0, -5.0), r_inf=_up(-70.0, -5.0),
        tau_n=_const(5.0), tau_h=_const(5.0), tau_r=_const(50.0))


def toy_params() -> NetworkParams:
    return NetworkParams(
        stn=_cell(10.0), gpe=_cell(5.0),
        gpe_to_stn=SynapseParams(g=1.0, V_syn=-90.0, alpha=1.0, beta=0.1, theta=-20.0, H_inf=_up(0.0, 5.0)),
        stn_to_gpe=SynapseParams(g=0.5, V_syn=0.0, alpha=1.0, beta=0.5, theta=-20.0, H_inf=_up(0.0, 5.0)),
        source=SOURCE)
