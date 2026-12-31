"""The two networks of Sheheitli et al. (2026): 5,000 STN cells coupled to each other, or an STN-GPe loop.

Cells 0 to n_stn - 1 are STN, the rest GPe. All synapses onto a cell from one population decay with one time constant,
so their gating variables are summed into a conductance per cell; the result is the same.

One step (the order is ours; we found none in the paper): two half steps of the voltage equation, one Euler step of the recovery
variable with the new voltage, decay of the conductances, resets, then the arrival of spikes.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import params as p
from .params import Readings

CACHED = 512  # cells updated at a time, so that their arrays stay in the first-level cache

# The kernels aren't cached on disk: numba wouldn't notice a change to the constants in params.py.


@njit(nogil=True, fastmath={"reassoc", "nsz"})  # lets the sums use vector instructions
def _mean_synaptic(v, ge, gi, n):
    total = 0.0
    for i in range(n):
        total += ge[i] * (p.E_EXC - v[i]) + gi[i] * (p.E_GABA - v[i])
    return total / n


@njit(nogil=True, fastmath={"reassoc", "nsz"})
def _mean_membrane(v, u, ge, gi, drive, extra, n):
    total = 0.0
    for i in range(n):
        total += (0.04 * v[i] * v[i] + 5.0 * v[i] + 140.0 - u[i] + drive[i]
                  + ge[i] * (p.E_EXC - v[i]) + gi[i] * (p.E_GABA - v[i]))
    return total / n + extra


@njit(nogil=True)
def _update(lo, hi, stim, v, u, ge, gi, a, b, drive, keep_e, keep_i):
    """One step of cells lo to hi - 1 up to the decay of their conductances. Slices and one short loop per array, so that the
    compiler can use vector instructions: the same operations in the same order for every cell."""
    half = 0.5 * p.DT_MS
    v, u, ge, gi, a, b, drive = v[lo:hi], u[lo:hi], ge[lo:hi], gi[lo:hi], a[lo:hi], b[lo:hi], drive[lo:hi]
    for i in range(hi - lo):
        fixed = 140.0 - u[i] + drive[i] + ge[i] * p.E_EXC + gi[i] * p.E_GABA + stim
        slope = 5.0 - ge[i] - gi[i]
        x = v[i]
        x += half * ((0.04 * x + slope) * x + fixed)
        x += half * ((0.04 * x + slope) * x + fixed)
        v[i] = x
    for i in range(hi - lo):
        u[i] += p.DT_MS * a[i] * (b[i] * v[i] - u[i])
    for i in range(hi - lo):
        ge[i] *= keep_e
    for i in range(hi - lo):
        gi[i] *= keep_i


@njit(nogil=True)
def _any_spike(v, lo, hi):
    hits = 0
    for i in range(lo, hi):  # no early exit, so that it uses vector instructions
        hits += v[i] >= p.V_PEAK
    return hits > 0


@njit(nogil=True)
def _advance(n, n_stn, v, u, ge, gi, a, b, c, d, drive, start, middle, target, weight, delay, keep_e, keep_i,
             ring, ring_count, pos, stim, membrane, lfp, spikes):
    """`n` steps in place. Returns (ring position, spike count); a count above len(spikes) means the buffer was too small.

    `weight[s, t]` and `delay[s, t]` (steps) go from population s to population t (0 STN, 1 GPe)."""
    size, count, slots = len(v), 0, len(ring)
    for t in range(n):
        for first, last, extra in ((0, n_stn, stim[t]), (n_stn, size, 0.0)):
            for lo in range(first, last, CACHED):
                _update(lo, min(last, lo + CACHED), extra, v, u, ge, gi, a, b, drive, keep_e, keep_i)
        k = 0
        for lo in range(0, size, 64):
            hi = min(size, lo + 64)
            if not _any_spike(v, lo, hi):
                continue
            for i in range(lo, hi):
                if v[i] >= p.V_PEAK:
                    v[i] = c[i]
                    u[i] += d[i]
                    ring[pos, k] = i
                    k += 1
                    if count < len(spikes):
                        spikes[count, 0], spikes[count, 1] = t, i
                    count += 1
        ring_count[pos] = k
        for onto in range(2):
            for source in range(2):
                if weight[source, onto] == 0.0:
                    continue
                slot = (pos - delay[source, onto]) % slots
                w = weight[source, onto]
                g = ge if source == 0 else gi
                for q in range(ring_count[slot]):
                    j = ring[slot, q]
                    if (j >= n_stn) != (source == 1):
                        continue
                    lo, hi = (start[j], middle[j]) if onto == 0 else (middle[j], start[j + 1])
                    for m in range(lo, hi):
                        g[target[m]] += w
        pos = (pos + 1) % slots
        lfp[t] = (_mean_membrane(v, u, ge, gi, drive, stim[t], n_stn) if membrane
                  else _mean_synaptic(v, ge, gi, n_stn))
    return pos, count


def lorentzian(q: np.ndarray, center: float, half_width: float) -> np.ndarray:
    """Lorentzian quantile function."""
    return center + half_width * np.tan(np.pi * (q - 0.5))


class Wiring:
    """The one random network of a study: connections and the quantiles behind both spreads. Shared by every coupling,
    excitability and starting state, and safe to share between threads. `loop` adds the GPe and drops STN to STN."""

    def __init__(self, network_seed: int, *, loop: bool = False, n_stn: int = p.N_STN, n_gpe: int = p.N_GPE):
        rng = np.random.default_rng([network_seed, int(loop)])
        self.network_seed, self.loop, self.n_stn, self.n_gpe = network_seed, loop, n_stn, n_gpe if loop else 0
        n = self.n_stn + self.n_gpe
        if n > np.iinfo(np.uint16).max:
            raise ValueError("too many cells for 16-bit indices")
        self.q_c, self.q_eta = rng.uniform(*p.QUANTILES, n_stn), rng.uniform(*p.QUANTILES, n_stn)
        self.q_xi = rng.uniform(*p.QUANTILES, self.n_gpe)
        targets, self.start, self.middle = [], np.zeros(n + 1, np.int64), np.zeros(n, np.int64)
        for j in range(n):
            hit = rng.random(n) < p.P_CONNECT
            hit[j] = False
            if loop and j < n_stn:
                hit[:n_stn] = False
            row = np.flatnonzero(hit)
            targets.append(row.astype(np.uint16))
            self.middle[j] = self.start[j] + np.searchsorted(row, n_stn)
            self.start[j + 1] = self.start[j] + len(row)
        self.target = np.concatenate(targets)


class Network:
    """One network with its state.

    `coupling` is J (STN alone) or J_loop, `c_bar` the median STN reset potential. `seed` draws the starting voltages
    only, never from the wiring's random numbers, also when the two seeds are equal.
    `delay_ms` is each leg of the loop. `coupling` may be changed between calls with `set_coupling`.
    """

    def __init__(self, wiring: Wiring, c_bar: float, coupling: float, seed, *, readings: Readings = Readings(),
                 delay_ms: float = p.LOOP_DELAY_MS):
        self.wiring, self.readings = wiring, readings
        ns, ng, loop = wiring.n_stn, wiring.n_gpe, wiring.loop
        # its own branch of the seed tree, so that no seed can repeat the draws in `Wiring`
        own = np.random.SeedSequence(seed, spawn_key=(1,))
        self._start = np.random.default_rng(own).uniform(*p.V_START, ns + ng)
        stn = p.LOOP_STN if loop else p.STN

        def column(name: str) -> np.ndarray:
            return np.repeat([getattr(stn, name), getattr(p.GPE, name)], [ns, ng])

        self._a, self._b, self._c, self._d = (column(k) for k in "abcd")
        self._c[:ns] = np.clip(lorentzian(wiring.q_c, c_bar, p.C_HALF_WIDTH), *p.C_CLIP)
        self._drive = column("i_ext")
        self._drive[:ns] += lorentzian(wiring.q_eta, p.ETA_CENTER, p.ETA_HALF_WIDTH)
        self._drive[ns:] += lorentzian(wiring.q_xi, 0.0, p.XI_HALF_WIDTH)
        tau_e, tau_i = (p.TAU_AMPA, p.TAU_GABA) if loop else (p.TAU_SYN, p.TAU_GABA)
        self._keep = tuple(1.0 - p.DT_MS / tau if readings.decay == "euler" else math.exp(-p.DT_MS / tau)
                           for tau in (tau_e, tau_i))
        self._delay = np.zeros((2, 2), np.int64)
        if loop:
            leg = round(delay_ms / p.DT_MS)
            if leg < 0 or not math.isclose(leg * p.DT_MS, delay_ms, abs_tol=1e-9):
                raise ValueError(f"the delay must be a whole number of {p.DT_MS} ms steps")
            self._delay[:] = [[0, leg], [leg, round(p.GPE_GPE_DELAY_MS / p.DT_MS)]]
        self.v, self.u = self._start.copy(), self._b * self._start
        self._ge, self._gi = np.zeros(ns + ng), np.zeros(ns + ng)
        slots = int(self._delay.max()) + 1
        self._ring, self._ring_count, self._pos = np.zeros((slots, ns + ng), np.uint16), np.zeros(slots, np.int64), 0
        self._weight = np.zeros((2, 2))
        self._set_weights(coupling)
        self.steps = 0

    def _set_weights(self, coupling: float) -> None:
        if coupling < 0:
            raise ValueError("the coupling can't be negative")
        ns, ng = self.wiring.n_stn, self.wiring.n_gpe
        self.coupling = coupling
        if self.wiring.loop:
            self._weight[:] = [[0.0, coupling / (p.P_CONNECT * ns)],
                               [coupling / (p.P_CONNECT * ng), p.W_GG / (p.P_CONNECT * ng)]]
        else:
            self._weight[0, 0] = coupling / (p.P_CONNECT * ns)

    def set_coupling(self, coupling: float) -> None:
        """Change J and rescale the conductances with it, so the gating state is kept (Bistability continuation)."""
        if self.wiring.loop:
            raise ValueError("the paper sweeps the coupling of the STN-only model")
        if self.coupling == 0:
            raise ValueError("the conductances can't be rescaled from a coupling of 0")
        self._ge *= coupling / self.coupling
        self._set_weights(coupling)

    def advance(self, n: int, stim: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """`n` steps of 0.05 ms. Returns the spikes, one row (step within this call, cell) each, and the LFP stand-in
        after every step. `stim` is a current added to every STN cell in each step (ours; the paper has none)."""
        stim = np.zeros(n) if stim is None else np.asarray(stim, dtype=float)
        if stim.shape != (n,):
            raise ValueError("stim must have one value per step")
        # untouched pages of an empty array cost no memory; 1 kHz per cell is far above any rate here
        spikes = np.empty((max(1000, int(n * p.DT_MS + 1) * len(self.v)), 2), np.int32)
        lfp = np.empty(n)
        w = self.wiring
        self._pos, count = _advance(n, w.n_stn, self.v, self.u, self._ge, self._gi, self._a, self._b, self._c, self._d,
                                    self._drive, w.start, w.middle, w.target, self._weight, self._delay, *self._keep,
                                    self._ring, self._ring_count, self._pos, stim, w.loop, lfp, spikes)
        if count > len(spikes):
            raise RuntimeError("more than 1000 spikes per second and cell")
        self.steps += n
        return spikes[:count].copy(), lfp

    def record(self, seconds: int) -> tuple[np.ndarray, np.ndarray]:
        """`advance` over whole seconds, one second at a time to keep the spike buffer small."""
        spikes, lfp = [], []
        for k in range(seconds):
            s, x = self.advance(p.STEPS_PER_S)
            s[:, 0] += k * p.STEPS_PER_S
            spikes.append(s)
            lfp.append(x)
        return np.concatenate(spikes), np.concatenate(lfp)


def isolated_cells(c: np.ndarray, current: float, *, loop: bool = False, readings: Readings = Readings()) -> Network:
    """Unconnected STN cells, one per reset potential in `c`, all driven by the same constant `current` (Fig. 1, S10 Fig)."""
    c = np.asarray(c, dtype=float)
    net = Network(Wiring(0, loop=loop, n_stn=len(c), n_gpe=1), -60.0, 0.0, 0, readings=readings)
    net._c[: len(c)] = c
    net._drive[: len(c)] = current
    return net
