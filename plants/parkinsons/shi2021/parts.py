"""The wiring, synapses and inputs of the Shi, Du & Wang (2021) network, in plain numpy.

Written from this paper alone (PMC7984917). `model.py` is the compiled network; the tests hold it to these
pieces. Constants we didn't find in the paper are required arguments. Units as in `params.py`.
"""
from __future__ import annotations

import numpy as np

from .params import (ALPHA_DAMPING, ALPHA_DRIVE, ALPHA_STIFFNESS, CELLS, FAN_IN, G_EX_AMPLITUDE,
                     I_APP, I_STR_GPI, SPIKE_THRESHOLD, V_CAT)


# ---------------------------------------------------------------- wiring
def random_wiring(rng):
    """One random draw of the network (2.1): {(pre, post): W}, with W[i, j] = 1 when
    presynaptic cell j projects to postsynaptic cell i. Sources of a cell are distinct, and a GPe
    cell never inhibits itself."""
    wiring = {}
    for (pre, post), k in FAN_IN.items():
        w = np.zeros((CELLS, CELLS))
        for i in range(CELLS):
            pool = [j for j in range(CELLS) if pre != post or j != i]
            w[i, rng.choice(pool, size=k, replace=False)] = 1.0
        wiring[pre, post] = w
    return wiring


# ---------------------------------------------------------------- synapses
def synaptic_current(v_post, s_pre, w, *, g, e_rev):
    """Eq. 4: g (V_post - E) sum_j S_j, outward positive."""
    return g * (np.asarray(v_post, float) - e_rev) * (w @ np.asarray(s_pre, float))


def crosses_threshold(v_before, v_now):
    """1 where a cell crosses -10 mV upwards between two time steps (2.2). How long
    u then stays 1 is up to the caller, and the size of S grows with it."""
    return ((np.asarray(v_before) < SPIKE_THRESHOLD) & (np.asarray(v_now) >= SPIKE_THRESHOLD)).astype(float)


def alpha_synapse_rates(s, z, u):
    """Eq. 5, the second-order synapse of the STN's output: (dS/dt, dz/dt)."""
    return z, ALPHA_DRIVE * u - ALPHA_DAMPING * z - ALPHA_STIFFNESS * s


def h_inf(v, *, theta, sigma):
    """Smooth step of Eq. 6. We use the logistic function, 1 / (1 + exp(-(V - theta)/sigma))."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(v, float) - theta) / sigma))


def first_order_rate(s, v_pre, *, a, b, theta_pre, theta, sigma):
    """Eq. 6, the synapse of the GPe's output: dS/dt."""
    s = np.asarray(s, float)
    return a * (1.0 - s) * h_inf(np.asarray(v_pre, float) - theta_pre, theta=theta, sigma=sigma) - b * s


# ---------------------------------------------------------------- inputs
def cortical_conductance(t_ms, *, g_min, freq_hz):
    """Eq. 7: g_ex = g_min + 0.01 sin(2 pi f t / 1000)."""
    return g_min + G_EX_AMPLITUDE * np.sin(2.0 * np.pi * freq_hz * np.asarray(t_ms, float) / 1000.0)


def cortical_current(v_stn, t_ms, *, g_min, freq_hz):
    """Eq. 7: cortex to every STN cell, outward positive (Eq. 1 subtracts it). For a
    blocked hyperdirect pathway leave the current out (3.1); g_min = 0 would keep the sine."""
    return cortical_conductance(t_ms, g_min=g_min, freq_hz=freq_hz) * (np.asarray(v_stn, float) - V_CAT)


def input_current(post, state, *, from_gpe, from_stn=None, from_cortex=0.0, i_str_gpe=None):
    """The whole input I_syn of one population (Eqs. 1-3), to add to C dV/dt.

    `from_*` are Eq. 4 or Eq. 7 currents, outward positive, and all are subtracted, so the STN excites
    its targets. Striatal currents are negative constants, and are added.
    """
    total = I_APP[state][post] - np.asarray(from_gpe, float)
    if post == "stn":
        if from_stn is not None or i_str_gpe is not None:
            raise ValueError("the STN gets input from the GPe and the cortex only")
        return total - from_cortex
    if from_stn is None:
        raise ValueError(f"{post} needs the STN's current")
    if np.any(from_cortex):
        raise ValueError("the cortex projects to the STN only")
    if post == "gpe":
        if i_str_gpe is None:
            raise ValueError("gpe needs i_str_gpe, which the paper varies from -14 to 0")
        return total - from_stn + i_str_gpe
    if i_str_gpe is not None:
        raise ValueError("i_str_gpe goes to the GPe; the GPi's striatal current is fixed")
    return total - from_stn + I_STR_GPI
