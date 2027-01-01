"""The E-I network of Olumuyiwa & Kumar (2025): Eqs. 1 to 11, Euler at 0.1 ms.

Neurons 0 to 399 are excitatory, 400 to 499 inhibitory. All synapses share their time constants, so Eqs. 3
and 4 are summed over a neuron's inputs instead of being kept per synapse; the result is the same.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import params as p
from .params import N_E, N_I, Readings, Stimulation

N = N_E + N_I
DELAY = round(p.T_DELAY / p.DT_MS)


@njit(cache=True, nogil=True)
def _advance(rng, v, s, x, pre, post, w, mask_ei, ring, pos, n, noise, mu, bounds, k_ei, plastic, jump, drive, reach,
             spikes, w_mean):
    """`n` Euler steps in place. Returns (ring position, spike count). `w[j, i]` holds J W / C from j to i, signed."""
    dt, count = p.DT_MS, 0
    keep_pre, keep_post = 1.0 - dt / p.TAU_LTP, 1.0 - dt / p.TAU_LTD
    fired = np.empty(N, np.int64)
    n_syn = max(1, mask_ei.sum())
    for t in range(n):
        for i in range(N):
            side = 0 if i < N_E else 1
            v[i] += dt / p.TAU_M * (-v[i] + s[i] + mu[i] + drive[t, side] * reach[i]) + noise[i] * rng.standard_normal()
            s[i] += dt / p.TAU_D * (x[i] - s[i])
            x[i] -= dt / p.TAU_R * x[i]
        for j in range(N):  # spikes from t_delay ago arrive, with the weight of now (Eq. 4)
            if ring[pos, j]:
                ring[pos, j] = False
                for i in range(N):
                    x[i] += w[j, i] / p.TAU_R
        k = 0
        for i in range(N):
            if v[i] >= p.V_THRES:
                v[i] = p.V_RESET
                ring[pos, i] = True
                fired[k] = i
                k += 1
                if count < len(spikes):
                    spikes[count, 0], spikes[count, 1] = t, i
                count += 1
        pos = (pos + 1) % DELAY
        if plastic:
            for j in range(N_E):
                pre[j] *= keep_pre
            for i in range(N_I):
                post[i] *= keep_post
            for q in range(k):  # traces of earlier steps only: simultaneous spikes change nothing (Eqs. 7, 8)
                f = fired[q]
                if f < N_E:
                    for i in range(N_I):
                        if mask_ei[f, i]:
                            w[f, N_E + i] = max(bounds[0], w[f, N_E + i] + k_ei * p.ETA * p.A_LTD * post[i])
                else:
                    i = f - N_E
                    for j in range(N_E):
                        if mask_ei[j, i]:
                            w[j, f] = min(bounds[1], w[j, f] + k_ei * p.ETA * p.A_LTP * pre[j])
            for q in range(k):
                f = fired[q]
                if f < N_E:
                    pre[f] += jump[0]
                else:
                    post[f - N_E] += jump[1]
        if (t + 1) % 1000 == 0:  # every 100 ms
            total = 0.0
            for j in range(N_E):
                for i in range(N_I):
                    if mask_ei[j, i]:
                        total += w[j, N_E + i]
            w_mean[t // 1000] = total / n_syn * p.C_CROSS
    return pos, count


def reach(stim: Stimulation) -> np.ndarray:
    """A_i / A_max of every neuron (Eq. 11)."""
    out = []
    for n, d in ((N_E, p.D_E), (N_I, p.D_I)):
        side = math.isqrt(n)
        centre = math.sqrt(0.5 * n) + 1.0 if stim.centre == "formula" else side // 2 + 1.0
        a = np.arange(1, side + 1) - centre
        out.append(np.exp(-d * stim.spacing * np.hypot(*np.meshgrid(a, a, indexing="ij"))).ravel())
    return np.concatenate(out)


def pulse_train(n: int, start: int, frequency_hz: float, amplitude: float, width_is: str) -> tuple[np.ndarray, np.ndarray]:
    """(drive, onsets) over `n` steps, `start` steps after the train began: A_max of E and I in each step, and the steps
    a pulse starts in. A positive amplitude desynchronizes: I gets its positive phase first, E its negative one."""
    width = round(p.PULSE_WIDTH_MS / p.DT_MS) // (2 if width_is == "pulse" else 1)
    period = 1000.0 / (frequency_hz * p.DT_MS)  # steps
    if period < 2 * width:
        raise ValueError(f"pulses overlap at {frequency_hz} Hz")
    k = np.arange(start, start + n)
    index = np.floor((k + 0.5) / period)
    since = k - np.round(index * period)
    wave = np.where(since < width, 1.0, np.where(since < 2 * width, -1.0, 0.0)) * amplitude
    return np.stack([-wave, wave], axis=1), np.flatnonzero(since == 0)


class Network:
    """One network with its state. `j_ei` is J_EI in mV; `plastic=False` freezes the E-to-I weights."""

    def __init__(self, j_ei: float, readings: Readings, seed, *, plastic: bool = True, reach: np.ndarray | None = None):
        if j_ei <= 0:
            raise ValueError("j_ei must be positive")
        self.rng = np.random.default_rng(seed)
        self.plastic, self.reach = plastic, np.zeros(N) if reach is None else reach
        e, i = slice(0, N_E), slice(N_E, N)
        self._w = np.zeros((N, N))
        for a, b, prob, j, c in ((e, e, p.P_EE, p.J_EE, p.C_SAME), (e, i, p.P_EI, j_ei, p.C_CROSS),
                                 (i, e, p.P_IE, -p.J_IE, p.C_CROSS), (i, i, p.P_II, -p.J_II, p.C_SAME)):
            shape = self._w[a, b].shape
            mask = self.rng.random(shape) < prob
            if a == b:
                np.fill_diagonal(mask, False)
            w = self.rng.uniform(*p.W_INIT, shape)
            if a == e and b == i:
                self.mask_ei = mask
                if readings.w_ei_start == "table":
                    w[:] = p.W_EI0
                if plastic:
                    w = np.clip(w, *(x / j_ei for x in p.WEIGHT_BOUNDS_MV))
            self._w[a, b] = np.where(mask, w * j / c, 0.0)
        self._mu = np.repeat([p.MU_E, p.MU_I], [N_E, N_I])
        sigma = np.repeat([p.SIGMA_E, p.SIGMA_I], [N_E, N_I])
        scale = math.sqrt(p.DT_MS / p.TAU_M) if readings.noise == "white" else p.DT_MS / math.sqrt(p.TAU_M)
        self._noise = sigma * scale
        tau = (p.TAU_LTP, p.TAU_LTD) if readings.trace_jump == "a0_over_tau" else (1.0, 1.0)
        self._jump = (p.A_0 / tau[0], p.A_0 / tau[1])
        self._k = j_ei / p.C_CROSS
        self._bounds = tuple(x / p.C_CROSS for x in p.WEIGHT_BOUNDS_MV)
        self.v = self.rng.uniform(p.V_RESET, p.V_THRES, N)
        self._s, self._x = np.zeros(N), np.zeros(N)
        self._pre, self._post = np.zeros(N_E), np.zeros(N_I)
        self._ring, self._pos = np.zeros((DELAY, N), dtype=bool), 0
        self.steps = 0

    @property
    def weights_mv(self) -> np.ndarray:
        """J_EI W_EI of every E-to-I synapse."""
        return self._w[:N_E, N_E:][self.mask_ei] * p.C_CROSS

    @property
    def mean_weight_mv(self) -> float:
        return float(self.weights_mv.mean())

    def advance(self, n: int, drive: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """`n` steps of 0.1 ms. Returns the spikes, one row (step within this call, neuron) each, and the mean E-to-I
        weight (mV) every 100 ms. `drive` is (n, 2): A_max for E and I in each step."""
        drive = np.zeros((n, 2)) if drive is None else drive
        if drive.shape != (n, 2):
            raise ValueError("drive must have one row per step")
        # room for every neuron firing every step; untouched pages of an empty array cost no memory
        spikes, w_mean = np.empty((n * N, 2), np.int32), np.empty(n // 1000)
        self._pos, count = _advance(self.rng, self.v, self._s, self._x, self._pre, self._post, self._w, self.mask_ei,
                                    self._ring, self._pos, n, self._noise, self._mu, self._bounds, self._k, self.plastic,
                                    self._jump, drive, self.reach, spikes, w_mean)
        self.steps += n
        return spikes[:count].copy(), w_mean
