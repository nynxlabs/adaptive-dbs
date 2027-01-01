"""Parts of Hahn & McIntyre 2010, in the units of `params.py`.

A constant we didn't find is a required argument, never a default. Choices marked "ours" are listed in README.md.
"""
from __future__ import annotations

import numpy as np

from .params import (ACTIVE_MS, CHANNELS, DBS_FRACTION, DBS_HZ, DBS_P_ACTIVATE, EPS_CA, FARADAY, K_CA, N, RHYTHM_HZ, T_RISE,
                     Cell, CellSettings, Gate, InputIntervals)


# ---------------------------------------------------------------- cells (§ 2.1 and Appendix)
def steady(gate: Gate, u):
    """A gate's steady state at u: voltage (mV), or calcium for a gate that reads it."""
    half, slope = gate.steady
    return 1.0 / (1.0 + np.exp((np.asarray(u, float) - half) / slope))


def tau(gate: Gate, v):
    """A gate's time constant (ms) at voltage v: base + sigmoid + tail."""
    v = np.asarray(v, float)
    out = np.full(v.shape, gate.base)
    if gate.sigmoid:
        size, half, slope = gate.sigmoid
        out = out + size / (1.0 + np.exp(-(v - half) / slope))
    if gate.tail:
        size, ref, slope = gate.tail
        out = out + size * np.exp(-(v - ref) / slope)
    return out


def steady_gates(cell: Cell, v, cai):
    """Every gate at its steady state."""
    return {name: steady(g, cai if g.reads == "calcium" else v) for name, g in cell.gates.items()}


def ionic_currents(cell: Cell, v, gates, settings: CellSettings):
    """Each membrane current in mA/cm^2, outward positive."""
    out = {}
    for name, c in cell.currents.items():
        open_share = 1.0
        for gate, power in c.powers.items():
            open_share = open_share * gates[gate] ** power
        out[name] = c.g * open_share * (v - getattr(settings, f"e_{c.ion}"))
    return out


def dcai_dt(i_ca, cai):
    """Calcium's rate of change per ms. `i_ca` is the sum of the calcium currents, in mA/cm^2. No extra unit factor (ours)."""
    return EPS_CA * (-i_ca / (2.0 * FARADAY) - K_CA * cai)


def cell_derivatives(cell: Cell, v, cai, gates, i_syn, i_ext, settings: CellSettings):
    """dV/dt (mV/ms), dCai/dt and each gate's rate. `i_syn` (outward positive) and `i_ext` are in nA."""
    i = ionic_currents(cell, v, gates, settings)
    to_density = 100.0 / settings.area                      # nA / um^2 -> mA/cm^2
    dv = 1e3 / settings.cm * (-sum(i.values()) - (i_syn - i_ext) * to_density)
    i_ca = sum(i[name] for name, c in cell.currents.items() if c.ion == "ca")
    target = steady_gates(cell, v, cai)
    return dv, dcai_dt(i_ca, cai), {g: (target[g] - gates[g]) / tau(cell.gates[g], v) for g in gates}


# ---------------------------------------------------------------- synapses (§ 2.1 and Appendix)
def synapse_trace(event_ms, t_ms, *, alpha, beta, g_max):
    """Conductance of one synapse at times t_ms, in the unit of g_max.

    It rises toward g_max at rate alpha (1/ms) for T_RISE after an event, or longer if another event lands in that time, then
    decays at rate beta (1/ms). `event_ms` are arrival times, so add `DELAY` to the times of the spikes.
    """
    if alpha <= 0 or beta <= 0:
        raise ValueError("alpha and beta must be positive rates (1/ms)")
    spans = []                                              # merged rising windows
    for t in np.sort(np.asarray(event_ms, float)):
        if spans and t <= spans[-1][1]:
            spans[-1][1] = t + T_RISE
        else:
            spans.append([t, t + T_RISE])
    t_ms = np.asarray(t_ms, float)
    out = np.zeros_like(t_ms)
    r_off, t_off = 0.0, -np.inf
    for k, (on, off) in enumerate(spans):
        r_on = r_off * np.exp(-beta * (on - t_off)) if r_off else 0.0
        rising = (t_ms >= on) & (t_ms < off)
        out[rising] = g_max + (r_on - g_max) * np.exp(-alpha * (t_ms[rising] - on))
        r_off, t_off = g_max + (r_on - g_max) * np.exp(-alpha * (off - on)), off
        end = spans[k + 1][0] if k + 1 < len(spans) else np.inf
        falling = (t_ms >= off) & (t_ms < end)
        out[falling] = r_off * np.exp(-beta * (t_ms[falling] - off))
    return out


# ---------------------------------------------------------------- wiring (§ 2.1)
def channel(pop, cell):
    """Channel of a cell. Cells of one channel are numbered together (ours)."""
    return np.asarray(cell) // (N[pop] // CHANNELS)


def own_channel_pairs(pre, post):
    """(pre, post) cell pairs of the two pathways that stay inside a channel: STN to GPe, and GPe to GPi."""
    if (pre, post) not in (("stn", "gpe"), ("gpe", "gpi")):
        raise ValueError(f"{pre} to {post} isn't built: we haven't found which channels it reaches")
    i, j = np.meshgrid(np.arange(N[pre]), np.arange(N[post]), indexing="ij")
    return np.argwhere(channel(pre, i) == channel(post, j))


# ---------------------------------------------------------------- inputs from the cortex and striatum (§ 2.2)
def _interval(rng, mean, sd):
    """A normal interval. Draws that aren't positive are drawn again (ours)."""
    while True:
        x = rng.normal(mean, sd)
        if x > 0:
            return x


def active_phases(rng, t_end_ms, p_active, intervals: InputIntervals):
    """(start, end) in ms of one input's active phases.

    At every beat of the 16 Hz rhythm the input turns active with probability `p_active`, after a short random delay. The
    first beat is at 0 (ours).
    """
    out = []
    for beat in np.arange(0.0, t_end_ms, 1000.0 / RHYTHM_HZ):
        if rng.random() < p_active:
            start = beat + _interval(rng, intervals.active_mean, intervals.active_sd)
            out.append((start, start + _interval(rng, *ACTIVE_MS)))
    return out


def input_train(rng, t_end_ms, *, p_active, background_mean, intervals: InputIntervals):
    """Spike times (ms) of one input. When it turns active or quiet, the next interval is drawn afresh (ours).

    So an active phase starts after one delay, and its first spike comes one interval later.
    """
    if not (np.isfinite(background_mean) and background_mean > 0):
        raise ValueError("background_mean must be a positive number")
    edges, t = [], 0.0
    for start, end in active_phases(rng, t_end_ms, p_active, intervals):
        start = max(start, t)
        edges += [(t, start, False), (start, max(end, start), True)]
        t = max(end, start)
    edges.append((t, t_end_ms, False))
    spikes = []
    for start, end, active in edges:
        mean, sd = ((intervals.active_mean, intervals.active_sd) if active
                    else (background_mean, intervals.background_sd))
        t = start + _interval(rng, mean, sd)
        while t < min(end, t_end_ms):
            spikes.append(t)
            t += _interval(rng, mean, sd)
    return np.array(spikes)


# ---------------------------------------------------------------- DBS and lesion (§ 2.4)
def central_block(fraction=DBS_FRACTION):
    """STN cells stimulated, or removed for a lesion: one block in the middle."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must lie between 0 and 1")
    n = round(fraction * N["stn"])
    first = (N["stn"] - n) // 2
    return np.arange(first, first + n)


def dbs_events(rng, t_end_ms, *, freq_hz=DBS_HZ, fraction=DBS_FRACTION, p=DBS_P_ACTIVATE):
    """(time in ms, STN cell) of every pulse that sets off an STN cell's output to GPe and GPi.

    Each pulse sets off each cell of the block with probability `p`, drawn for every cell and pulse (ours).
    """
    pulses, cells = np.arange(0.0, t_end_ms, 1000.0 / freq_hz), central_block(fraction)
    k, c = np.nonzero(rng.random((pulses.size, cells.size)) < p)
    return pulses[k], cells[c]
