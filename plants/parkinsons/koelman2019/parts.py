"""Parts of the Koelman & Lowery (2019) network: wiring, synapses and inputs.

Written from the paper alone (PMC6848887). These are building blocks, not a network: we haven't built
its STN and GPe cells (README), so nothing here fires and there is no `Plant`. A setting we didn't
find, and that changes the result, is a required argument. Units as in `params.py`.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .params import (AFFERENTS, BURST_FRACTION, BURST_ISI, CELLS, CTX_AFFERENTS_LEFT, HILL_N, K3, K4, KD,
                     PD_G, PD_GABAB_DECAY_MS, PD_U1, STATES, SURROGATES, SYNAPSES, Synapse)


def _check_state(state):
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}, not {state!r}")


# ---------------------------------------------------------------- wiring
def random_afferents(rng, state):
    """One random draw of the wiring: {(pre, post): array of source indices, one row
    per detailed postsynaptic cell}. The number of afferents is fixed, so fan-out varies.

    Our readings: the 10% Poisson stand-ins of the STN and GPe are sources like any other cell and
    take the last indices (from CELLS[pre] on); a cell's sources are distinct; a GPe cell never
    inhibits itself.
    """
    _check_state(state)
    out = {}
    for (pre, post), k in AFFERENTS.items():
        if pre == "ctx" and state == "parkinsonian":
            k = round(k * CTX_AFFERENTS_LEFT)
        n_pre = CELLS[pre] + SURROGATES.get(pre, 0)
        rows = []
        for i in range(CELLS[post]):
            row = rng.choice(n_pre - (pre == post), size=k, replace=False)
            rows.append(row + (row >= i) if pre == post else row)      # skip the cell itself
        out[pre, post] = np.array(rows)
    return out


# ---------------------------------------------------------------- synapses
def synapse(pre, post, receptor, state, *, table_state, ctx_factor=None):
    """One synapse of Tables 3 and 5 in `state`.

    `table_state`: which state the tables' values describe. We didn't find it, so you choose.
    `ctx_factor`: parkinsonian over control conductance of a cortical synapse: the ratio of the
    scaling factors in Shen & Johnson (2005), divided by the 0.7 of the synapses that remain. We haven't
    read that paper, so this is required whenever the two states differ.
    """
    _check_state(state)
    _check_state(table_state)
    s = SYNAPSES[pre, post, receptor]
    if state == table_state:
        return s
    if pre == "ctx":
        if ctx_factor is None:
            raise ValueError("we didn't find the cortical scaling: pass ctx_factor")
        g_factor = ctx_factor
    else:
        g_factor = PD_G[pre, post]
    sign = 1 if state == "parkinsonian" else -1
    u1_factor = PD_U1.get((pre, post), 1.0)
    longer = PD_GABAB_DECAY_MS if (pre, post, receptor) == ("gpe", "stn", "gabab") else 0.0
    return replace(s, g=s.g * g_factor ** sign, tau_decay=s.tau_decay + sign * longer,
                   u1=None if s.u1 is None else s.u1 * u1_factor ** sign)


def peak_factor(tau_rise, tau_decay):
    """(f_peak, t_peak) of Eqs. 12, 13: scales B - A so that one unit event peaks at 1."""
    t_peak = tau_rise * tau_decay / (tau_decay - tau_rise) * np.log(tau_decay / tau_rise)
    return 1.0 / (np.exp(-t_peak / tau_decay) - np.exp(-t_peak / tau_rise)), t_peak


def synapse_response(arrivals_ms, t_ms, syn: Synapse):
    """Response of one synapse to its spikes, solved exactly between them (Eqs. 8-13, 15):
    (B - A, G) at the times `t_ms`. G stays 0 unless the synapse is GABA_B.

    `arrivals_ms` are arrival times: the caller adds `syn.delay` to the spike times. A value at an
    arrival time already includes that spike.

    Order at a spike (our reading): U_SE jumps first and its new value sets the release; R is taken
    before its own jump.
    """
    if None in (syn.tau_rec, syn.tau_facil, syn.u1):
        raise ValueError("we didn't find this synapse's plasticity constants (GPe-GPe GABA_B): "
                         "fill in tau_rec, tau_facil and u1")
    arrivals, t = np.sort(np.asarray(arrivals_ms, float)), np.asarray(t_ms, float)
    f, _ = peak_factor(syn.tau_rise, syn.tau_decay)
    after = np.zeros((len(arrivals) + 1, 3))                           # A, B, G just after each spike

    def decay(state, dt):
        a = state[..., 0] * np.exp(-dt / syn.tau_rise)
        b = state[..., 1] * np.exp(-dt / syn.tau_decay)
        g = state[..., 2] * np.exp(-K4 * dt)
        if syn.gabab:
            for x0, x, tau in ((state[..., 1], b, syn.tau_decay), (-state[..., 0], -a, syn.tau_rise)):
                g = g + K3 * (x - x0 * np.exp(-K4 * dt)) / (K4 - 1.0 / tau)
        return np.stack([a, b, g], axis=-1)

    r, use, last = 1.0, 0.0, -np.inf
    for i, ta in enumerate(arrivals):
        dt = ta - last
        r = 1.0 - (1.0 - r) * np.exp(-dt / syn.tau_rec)
        use *= np.exp(-dt / syn.tau_facil)
        use += syn.u1 * (1.0 - use)
        state = decay(after[i], dt) if i else np.zeros(3)
        state[:2] += f * use * r
        after[i + 1] = state
        r -= use * r
        last = ta
    k = np.searchsorted(arrivals, t, side="right")
    since = np.where(k > 0, t - np.concatenate([[0.0], arrivals])[k], 0.0)
    out = decay(after[k], since)
    return out[..., 1] - out[..., 0], out[..., 2]


def mg_block(v):
    """Eq. 14: open fraction of NMDA receptors at `v` mV."""
    return 1.0 / (1.0 + np.exp(-0.062 * np.asarray(v, float)) / 3.57)


def synaptic_current(v, gating, g_protein, syn: Synapse):
    """Current of one synapse, outward positive (Eqs. 7, 14, 16), from `synapse_response`."""
    v = np.asarray(v, float)
    if syn.gabab:
        x = np.asarray(g_protein, float) ** HILL_N
        gate = x / (x + KD ** HILL_N)
    else:
        gate = np.asarray(gating, float) * (mg_block(v) if syn.nmda else 1.0)
    return syn.g * gate * (v - syn.e_rev)


# ---------------------------------------------------------------- inputs
def poisson_trains(rng, n, rate_hz, t_stop):
    """`n` independent Poisson spike trains on [0, t_stop) ms."""
    return [np.sort(rng.uniform(0.0, t_stop, k)) for k in rng.poisson(rate_hz * t_stop / 1000.0, n)]


def add_bursts(rng, trains, freq_hz, t_stop, *, spikes_per_burst, clear_window_ms, jitter_ms,
               first_onset_ms):
    """Add the oscillatory bursts to background trains (Modeling the Parkinsonian State).

    Every period a new random 10% of the cells fire one burst, with inter-spike intervals drawn from
    5-6 ms (uniformly: our reading). Background spikes in a window centred on the burst are deleted.
    Required, because we didn't find them or leave them to you:

    - `spikes_per_burst(rng)`: how many spikes a burst has; the paper varies it;
    - `clear_window_ms`: full width of the window, centred halfway between first and last burst spike;
    - `jitter_ms`: half-width of a uniform shift of each burst's onset; 0 starts every chosen cell
      together. Fig. 7 has a variation of 1 ms on the onset and the spikes; we shift the onset only;
    - `first_onset_ms`: a phase difference between two inputs is a difference in this.
    """
    background = [np.asarray(s, float) for s in trains]
    n = len(background)
    bursts = [[] for _ in range(n)]
    for onset in np.arange(first_onset_ms, t_stop, 1000.0 / freq_hz):
        for i in rng.choice(n, size=round(BURST_FRACTION * n), replace=False):
            isi = rng.uniform(*BURST_ISI, size=spikes_per_burst(rng) - 1)
            start = onset + rng.uniform(-jitter_ms, jitter_ms)
            bursts[i].append(start + np.concatenate([[0.0], np.cumsum(isi)]))
    out = []
    for s, own in zip(background, bursts):
        for b in own:
            s = s[np.abs(s - (b[0] + b[-1]) / 2.0) > clear_window_ms / 2.0]
        s = np.sort(np.concatenate([s, *own]))
        out.append(s[(s >= 0.0) & (s < t_stop)])
    return out
