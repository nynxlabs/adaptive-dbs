"""Connections, synapses and input of the Corbit et al. (2016) network. Units: ms, mV, mS/cm2, uA/cm2."""
from __future__ import annotations

import numpy as np

from .params import GPE_TO_MSN, INPUTS, N_CELLS, NOISE_SCALE, OSC_AMPLITUDE, V_CAT, V_CL, Synapse


def wire(rng: np.random.Generator, *, allow_self: bool, depleted: bool = False,
         gpe_to_msn: bool = False) -> dict[tuple[str, str], np.ndarray]:
    """Random connections, the same number of inputs for every cell of a group (Methods).

    Returns a boolean matrix, receiving x sending cells, for each (receiving, sending) pair of groups. Our choice:
    a cell's inputs all come from different cells. We haven't found whether a cell can connect to itself, so
    `allow_self` is required. `gpe_to_msn` adds the weak connection from the GPe to the MSNs (Fig. 4).

    The healthy and depleted networks are drawn separately: with the same seed, the connections onto the MSNs differ.
    """
    pairs = [(post, pre, syn) for post, row in INPUTS.items() for pre, syn in row.items()]
    if gpe_to_msn:
        pairs.append(("MSN", "GPe", GPE_TO_MSN))
    wiring = {}
    for post, pre, syn in pairs:
        n_pre, n_post = N_CELLS[pre], N_CELLS[post]
        matrix = np.zeros((n_post, n_pre), dtype=bool)
        for i in range(n_post):
            senders = np.arange(n_pre)
            if pre == post and not allow_self:
                senders = np.delete(senders, i)
            matrix[i, rng.choice(senders, syn.in_degree(n_pre, depleted), replace=False)] = True
        wiring[post, pre] = matrix
    return wiring


def gate_rate(s, release, syn: Synapse):
    """ds/dt = a H (1 - s) - b s, per ms (Methods, after Eq. 2).

    `release` is H, a smooth step from 0 to 1 in the sending cell's voltage. We haven't found its formula, so you
    give its value.
    """
    return syn.a * release * (1 - s) - syn.b * s


def synaptic_current(s, v, syn: Synapse, depleted: bool = False):
    """Eq. 2, in uA/cm2, into a receiving cell at `v` mV. Positive is outward."""
    return syn.conductance(depleted) * s * (v - V_CL)


def excitatory_current(g_ex, v):
    """I_ex = g_ex (V - V_cat), in uA/cm2 (Methods). Negative is inward."""
    return g_ex * (v - V_CAT)


def input_noise(rng: np.random.Generator, size=None):
    """Draws of sigma in Eq. 3. You choose how often to draw: we haven't found how long one draw lasts."""
    return rng.laplace(0.0, NOISE_SCALE, size)


def oscillating_g_ex(t_ms, f_hz: float, g_min: float, noise=0.0):
    """The rhythmic input of Eq. 3, in mS/cm2. `g_min` is the level it swings around. We haven't found its
    value, so it's required. The result isn't clipped, so with noise it can fall below 0."""
    return g_min + OSC_AMPLITUDE * (np.sin(2 * np.pi * f_hz * np.asarray(t_ms) / 1000) + noise)
