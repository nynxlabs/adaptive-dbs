"""The network of Ahmadi et al. (2026), Eqs. 1 to 3: 800 excitatory and 200 inhibitory cells, randomly connected.

Cells 0 to n_e - 1 are excitatory. One 0.01 ms step: fourth-order Runge-Kutta for the voltage with the noise held and
the alpha-function conductances exact, then the spike test and reset, then the arrival of spikes sent one delay ago.
"""
from __future__ import annotations

import copy
import math

import numpy as np
from numba import njit

from . import params as p
from .params import Readings

# The kernel isn't cached on disk: numba wouldn't notice a change to the constants in params.py.


@njit(nogil=True, inline="always")
def _rise(v):
    # bounded at V_PEAK: beyond it the cell has spiked, and the bound keeps the numbers finite
    return math.exp((min(v, p.V_PEAK) - p.V_TH) / p.DELTA_T)


@njit(nogil=True, inline="always")
def _rise_near(v, x, rise):
    """`_rise(v)` from `rise = _rise(x)`: a series within 0.04 mV (relative error under 1e-8), which saves most of the time."""
    s = (v - x) / p.DELTA_T
    return rise * (1.0 + s * (1.0 + s * (0.5 + s / 6.0))) if abs(s) < 0.02 else _rise(v)


@njit(nogil=True, inline="always")
def _slope(v, rise, ge, gi, current):
    return (-p.G_L * (v - p.E_L) + p.G_L * p.DELTA_T * rise + ge * (p.E_EX - v) + gi * (p.E_IN - v) + current) / p.C_M


@njit(nogil=True)
def _advance(n, step0, n_e, v, hold, ge, xe, gi, xi, start, target, weight, tau_in, cutoff, ref_steps, noise_steps,
             noise, held, ring, ring_count, pos, stim, spikes):
    """`n` steps in place. Returns (ring position, spike count); a count above len(spikes) means the buffer was too small.

    A conductance g and its helper x follow dx/dt = -x/tau, dg/dt = x - g/tau; a spike adds weight*e/tau to x, so g
    peaks at `weight` one tau later (Eq. 3). `noise` has a row for every redraw in this call; `held` is the row in force."""
    size, count, slots, h, row = len(v), 0, len(ring), p.DT_MS, 0
    half_e, half_i = math.exp(-0.5 * h / p.TAU_EX), math.exp(-0.5 * h / tau_in)
    for t in range(n):
        if (step0 + t) % noise_steps == 0:
            held[:] = noise[row]
            row += 1
        k = 0
        for i in range(size):
            e0, i0 = ge[i], gi[i]
            e1, i1 = (e0 + 0.5 * h * xe[i]) * half_e, (i0 + 0.5 * h * xi[i]) * half_i
            xe[i] *= half_e * half_e
            xi[i] *= half_i * half_i
            e2, i2 = (e0 * half_e * half_e + h * xe[i]), (i0 * half_i * half_i + h * xi[i])
            ge[i], gi[i] = e2, i2
            if hold[i] > 0:  # refractory: clamped at V_RESET
                hold[i] -= 1
                continue
            current, x = p.I_DC + held[i] + stim[t], v[i]
            rise = _rise(x)
            a = _slope(x, rise, e0, i0, current)
            y = x + 0.5 * h * a
            b = _slope(y, _rise_near(y, x, rise), e1, i1, current)
            y = x + 0.5 * h * b
            c = _slope(y, _rise_near(y, x, rise), e1, i1, current)
            y = x + h * c
            d = _slope(y, _rise_near(y, x, rise), e2, i2, current)
            x += h * (a + 2.0 * b + 2.0 * c + d) / 6.0
            if x >= cutoff:
                x = p.V_RESET
                hold[i] = ref_steps
                ring[pos, k] = i
                k += 1
                if count < len(spikes):
                    spikes[count, 0], spikes[count, 1] = t, i
                count += 1
            v[i] = x
        ring_count[pos] = k
        pos = (pos + 1) % slots  # now the slot written one delay ago
        for q in range(ring_count[pos]):
            j = ring[pos, q]
            source = 0 if j < n_e else 1
            onto = xe if source == 0 else xi
            for m in range(start[j], start[j + 1]):
                i = target[m]
                onto[i] += weight[source, 0 if i < n_e else 1]
    return pos, count


class Wiring:
    """One random network: every ordered pair of different cells is connected with probability 0.1. Shared, never changed."""

    def __init__(self, network_seed: int, *, n_e: int = p.N_E, n_i: int = p.N_I, p_connect: float = p.P_CONNECT):
        self.network_seed, self.n_e, self.n_i, self.n = network_seed, n_e, n_i, n_e + n_i
        hit = np.random.default_rng([network_seed, 0]).random((self.n, self.n)) < p_connect
        np.fill_diagonal(hit, False)
        self.start = np.concatenate([[0], np.cumsum(hit.sum(axis=1))]).astype(np.int64)
        self.target = np.nonzero(hit)[1].astype(np.int64)


class Network:
    """A network with its state. `seed` draws the noise (and the starting voltages, if they are drawn).

    `copy()` gives an independent twin that will see the same noise, so a pulsed run and its baseline differ only in
    the pulses."""

    def __init__(self, wiring: Wiring, seed: int, *, readings: Readings = Readings(), tau_in: float = p.TAU_IN):
        if tau_in <= 0:
            raise ValueError("the inhibitory time constant must be positive")
        self.wiring, self.readings, self.tau_in, self.steps = wiring, readings, tau_in, 0
        n = wiring.n
        self._rng = np.random.default_rng([seed, 1])
        self.v = (np.full(n, p.E_L) if readings.start == "leak"
                  else np.random.default_rng([seed, 2]).uniform(p.V_RESET, p.V_TH, n))
        self._hold = np.zeros(n, np.int64)
        self.ge, self._xe, self.gi, self._xi, self._held = (np.zeros(n) for _ in range(5))
        slots = round(p.DELAY_MS * p.STEPS_PER_MS) + 1
        self._ring, self._ring_count, self._pos = np.zeros((slots, n), np.int32), np.zeros(slots, np.int64), 0

    def copy(self) -> Network:
        twin = copy.copy(self)
        for name, value in vars(self).items():
            if isinstance(value, np.ndarray):
                setattr(twin, name, value.copy())
        twin._rng = copy.deepcopy(self._rng)
        return twin

    def advance(self, n: int, stim: np.ndarray | None = None) -> np.ndarray:
        """`n` steps of 0.01 ms. Returns the spikes, one row (step within this call, cell) each. `stim` is a current in
        pA added to every cell in each step."""
        stim = np.zeros(n) if stim is None else np.asarray(stim, dtype=float)
        if stim.shape != (n,):
            raise ValueError("stim must have one value per step")
        parts, most = [], 100 * p.STEPS_PER_MS  # 100 ms at a time keeps the noise table small
        for lo in range(0, n, most):
            part = self._chunk(min(most, n - lo), stim[lo: lo + most])
            part[:, 0] += lo
            parts.append(part)
        return np.concatenate(parts) if parts else np.zeros((0, 2), np.int64)

    def _chunk(self, n: int, stim: np.ndarray) -> np.ndarray:
        w, every = self.wiring, round(self.readings.noise_step_ms * p.STEPS_PER_MS)
        redraws = len(range(-self.steps % every, n, every))
        noise = p.NOISE_SD * self._rng.standard_normal((redraws, w.n))
        ref = round(p.T_REF_MS * p.STEPS_PER_MS)
        spikes = np.empty(((n // ref + 2) * w.n, 2), np.int64)
        weight = np.array([[p.W_EE, p.W_EI], [p.W_IE, p.W_II]]) * math.e / np.array([[p.TAU_EX], [self.tau_in]])
        self._pos, count = _advance(
            n, self.steps, w.n_e, self.v, self._hold, self.ge, self._xe, self.gi, self._xi, w.start, w.target, weight,
            self.tau_in, self.readings.cutoff, ref, every, noise, self._held, self._ring, self._ring_count, self._pos,
            stim, spikes)
        if not np.isfinite(self.v).all():
            raise FloatingPointError("a voltage is not finite")
        self.steps += n
        return spikes[:count].copy()
