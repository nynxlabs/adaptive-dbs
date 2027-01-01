"""Parts of the Wang et al. (2026) network.

Written from the paper alone (PMC13800911). These are building blocks, not a network: we haven't found
the ionic currents' gating functions (README), so there is no `Plant`. A setting we need and haven't
found is a required argument. Units as in `params.py`.
"""
from __future__ import annotations

import numpy as np

from .params import (CELLS, DBS_AMPLITUDE, DBS_WIDTH, FAN_IN, G_SYN, IZHIKEVICH, SPIKE_THRESHOLD,
                     STATES, TAU_ALPHA, V_INIT, V_PEAK)


# ---------------------------------------------------------------- network
def random_wiring(rng, *, allow_self):
    """One random draw (2.3): {(source, target): W}, W[i, j] = 1 when source cell j
    projects to target cell i. Sources of a cell are distinct. We haven't found whether a D1, D2 or GPe
    cell may pick itself, so `allow_self` has no default."""
    wiring = {}
    for (pre, post), k in FAN_IN.items():
        w = np.zeros((CELLS, CELLS))
        for i in range(CELLS):
            pool = [j for j in range(CELLS) if allow_self or pre != post or j != i]
            w[i, rng.choice(pool, size=k, replace=False)] = 1.0
        wiring[pre, post] = w
    return wiring


def synaptic_conductances(state):
    """Maximal conductance of all 19 pathways in "healthy" or "parkinsonian" (Tables 2, 5)."""
    return G_SYN | {k: g for k, g in STATES[state].items() if k != "g_m"}


def initial_voltage(population, rng):
    """V(0) of one population's cells (2.5). We haven't found the cortex's."""
    base, spread = V_INIT[population]
    return base + spread * (rng.random(CELLS) - 1.0)


# ---------------------------------------------------------------- synapses
def alpha_waveform(t_since_spike, delay, tau=TAU_ALPHA):
    """Eq. 8 without its conductance factor: x exp(-x), x = (t - t_d) / tau, 0 before the
    delay. Its peak is 1/e, one tau after the delay."""
    x = np.maximum((np.asarray(t_since_spike, float) - delay) / tau, 0.0)
    return x * np.exp(-x)


def double_exponential_waveform(t_since_spike, delay, tau_d, tau_r):
    """Eq. 9 without its conductance factor, scaled to peak at 1.

    Our change: S follows the running time t, and the peak time t_p is used in the scale factor f only."""
    t = np.asarray(t_since_spike, float) - delay
    peak = tau_d * tau_r / (tau_d - tau_r) * np.log(tau_d / tau_r)
    f = 1.0 / (np.exp(-peak / tau_d) - np.exp(-peak / tau_r))
    s = np.maximum(t, 0.0)
    return f * (np.exp(-s / tau_d) - np.exp(-s / tau_r))


def synaptic_current(v_post, s_pre, w, *, g, e_rev):
    """Eq. 7: g S (V - E), S = the mean of S_j over the cell's sources; outward positive.

    `s_pre` holds one waveform value per source cell. Our change: g is applied here only, not in the
    waveforms too. We haven't found the synaptic reversal potentials, so `e_rev` is required."""
    return g * (w @ np.asarray(s_pre, float)) / w.sum(axis=1) * (np.asarray(v_post, float) - e_rev)


def crosses_threshold(v_before, v_after):
    """True where V crosses -10 mV from below (2.5)."""
    return (np.asarray(v_before) < SPIKE_THRESHOLD) & (np.asarray(v_after) >= SPIKE_THRESHOLD)


# ---------------------------------------------------------------- cortex
def cortex_step(population, v, u, i_syn, dt):
    """One forward Euler step of Eq. 6, "rctx" or "ictx": (v, u, spiked).

    `i_syn` is the sum of the synaptic currents, outward positive (Eq. 6 subtracts them). A cell at
    or above 30 mV after the step is reset within it, which is our choice."""
    a, b, c, d = IZHIKEVICH[population]
    v, u = np.asarray(v, float), np.asarray(u, float)
    v_new = v + dt * (0.04 * v ** 2 + 5.0 * v + 140.0 - u - i_syn)
    u_new = u + dt * a * (b * v - u)
    spiked = v_new >= V_PEAK
    return np.where(spiked, c, v_new), np.where(spiked, u_new + d, u_new), spiked


# ---------------------------------------------------------------- stimulation
def dbs_current(t, frequency_hz, amplitude=DBS_AMPLITUDE, width=DBS_WIDTH):
    """Eq. 10, uA/cm^2 at time t (ms), added to C dV/dt of every cell of the target (Eq. 11).

    The pulse of each period T runs from T/2 - width to T/2. 0 Hz means no stimulation."""
    t = np.asarray(t, float)
    if frequency_hz == 0:
        return np.zeros_like(t)
    period = 1000.0 / frequency_hz
    if not 0 < width < period / 2:
        raise ValueError("the pulse has to be shorter than half a period")
    # the two Heaviside factors in terms of the phase; the rounding keeps grid times on the right side
    phase = np.round(np.mod(t, period), 9)
    return np.where((phase >= round(period / 2 - width, 9)) & (phase < round(period / 2, 9)), amplitude, 0.0)
