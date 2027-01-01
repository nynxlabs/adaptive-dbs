"""The Shi, Du & Wang (2021) network and its forward Euler integrator (2.5).

`Network` is one seeded copy: 10 STN, 10 GPe and 10 GPi cells. The cells are the ones of So, Kent & Grill
(2012), the paper's ref. 37, reused unchanged from `plants/parkinsons/so2012`. Wiring, inputs and the
second-order synapse follow this paper. Everything advances from the state at the start of a step.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from plants.parkinsons.so2012.model import _gather, _sig, gp_step, steady_gates, stn_step

from .params import (ALPHA_DAMPING, ALPHA_DRIVE, ALPHA_STIFFNESS, CELLS, DT, E_SYN, FAN_IN, FIRST, G_EX_AMPLITUDE,
                     G_SYN, I_APP, I_STR_GPI, POPULATIONS, RECORD_MS, SPIKE_THRESHOLD, U_READINGS, V0_RANGE,
                     V_CAT)
from .parts import random_wiring

PATHWAYS = ("stn_gpe", "stn_gpi", "gpe_stn", "gpe_gpe", "gpe_gpi")
# numba freezes module globals, so the values are compiled in
_GSE, _GSI, _GES, _GEE, _GEI = (float(G_SYN[k]) for k in PATHWAYS)
_ESE, _ESI, _EES, _EEE, _EEI = (float(E_SYN[k]) for k in PATHWAYS)
_KICK, _DZ, _DS, _THR = ALPHA_DRIVE, ALPHA_DAMPING, ALPHA_STIFFNESS, SPIKE_THRESHOLD
_RISE, _DECAY = FIRST["rise"], FIRST["decay"]
_H = (FIRST["theta"] + FIRST["shift"], FIRST["k"])          # H_inf(V - 20) is half open at -37 mV
_AMP, _VCAT = G_EX_AMPLITUDE, V_CAT


@njit(error_model="numpy")
def alpha_step(v0, v1, s, z, dt, u_reading):
    """Eq. 5 for the STN's output. `v0`, `v1`: voltages at the start and the end of the step. `u_reading`:
    0 u = 1 while the cell is above -10 mV, 1 u = 1 for the one step of an upward crossing, 2 z jumps by
    0.0234 at a crossing."""
    for i in range(s.size):
        kick = 0.0
        if u_reading == 0:
            kick = dt * _KICK if v0[i] > _THR else 0.0
        elif v0[i] < _THR <= v1[i]:
            kick = dt * _KICK if u_reading == 1 else _KICK
        ds = dt * z[i]
        z[i] += kick - dt * (_DZ * z[i] + _DS * s[i])
        s[i] += ds


# Not cached on disk: numba only watches this file, and the cells and constants come from others.
@njit(error_model="numpy", nogil=True)
def _run(steps, dt, k0, v, gs, gg, gi, S, z, pre, bias, cortex, g_min, freq_hz, u_reading, every, volts,
         spk_t, spk_i):
    """Advance `steps` steps. `v` rows: stn, gpe, gpi; `S` rows: stn, gpe. `volts` [pop, cell, sample] gets the
    voltages after every `every`-th step. Returns the number of spikes (upward crossings of -10 mV)."""
    n = v.shape[1]
    w = np.empty((11, n))
    v0 = np.empty((3, n))
    i_in = np.empty((3, n))
    a, b, c, d, e = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    n_spk = 0
    for k in range(steps):
        t = (k0 + k) * dt
        g_ex = g_min + _AMP * np.sin(2.0 * np.pi * freq_hz * t / 1000.0) if cortex else 0.0     # Eq. 7
        v0[:] = v
        _gather(S[1], pre[2], a)                    # GPe -> STN
        _gather(S[0], pre[0], b)                    # STN -> GPe
        _gather(S[1], pre[3], c)                    # GPe -> GPe
        _gather(S[0], pre[1], d)                    # STN -> GPi
        _gather(S[1], pre[4], e)                    # GPe -> GPi
        for i in range(n):                          # Eqs. 1-4; every synaptic current is subtracted
            i_in[0, i] = bias[0] - _GES * a[i] * (v[0, i] - _EES) - g_ex * (v[0, i] - _VCAT)
            i_in[1, i] = bias[1] - _GSE * b[i] * (v[1, i] - _ESE) - _GEE * c[i] * (v[1, i] - _EEE)
            i_in[2, i] = bias[2] - _GSI * d[i] * (v[2, i] - _ESI) - _GEI * e[i] * (v[2, i] - _EEI)
        stn_step(v[0], gs, dt, i_in[0], w)
        gp_step(v[1], gg, dt, i_in[1], w)
        gp_step(v[2], gi, dt, i_in[2], w)
        alpha_step(v0[0], v[0], S[0], z, dt, u_reading)
        _sig(v0[1], _H[0], _H[1], a)
        for i in range(n):                          # Eq. 6
            S[1, i] += dt * (_RISE * (1.0 - S[1, i]) * a[i] - _DECAY * S[1, i])
        for p in range(3):
            for i in range(n):
                if v0[p, i] < _THR <= v[p, i]:
                    if n_spk < spk_t.size:
                        spk_t[n_spk], spk_i[n_spk] = t + dt, p * n + i
                    n_spk += 1
        if (k0 + k + 1) % every == 0:
            volts[:, :, (k0 + k + 1) // every - k0 // every - 1] = v
    return n_spk


class Network:
    """One seeded network. `rng` draws the wiring, then the starting voltages.

    `i_str_gpe`: striatal current to the GPe, uA/cm^2, 0 or negative. `g_min`: cortical conductance, mS/cm^2;
    None removes the cortical current whole, sine included, as the paper does for the indirect pathway alone
    (3.1). `u_reading` is how long a spike drives the STN's synapses (params.py).
    """

    def __init__(self, state: str = "parkinsonian", rng: np.random.Generator | None = None, *, i_str_gpe: float = 0.0,
                 g_min: float | None = None, cortex_hz: float | None = None, u_reading: str = "while_above",
                 dt_ms: float = DT, record_ms: float = RECORD_MS):
        rng = rng if rng is not None else np.random.default_rng(0)
        if state not in I_APP:
            raise ValueError(f"state is one of {sorted(I_APP)}")
        if u_reading not in U_READINGS:
            raise ValueError(f"u_reading is one of {U_READINGS}")
        if i_str_gpe > 0:
            raise ValueError("i_str_gpe is an inhibitory current: 0 or negative")
        if (g_min is None) != (cortex_hz is None):
            raise ValueError("the cortical input needs both g_min and cortex_hz, or neither")
        self.dt, self.every = float(dt_ms), round(record_ms / dt_ms)
        if self.every < 1 or abs(self.every * self.dt - record_ms) > 1e-9:
            raise ValueError(f"dt_ms must divide record_ms = {record_ms}")
        self.wiring = random_wiring(rng)
        self.pre = np.array([[np.flatnonzero(row) for row in self.wiring[tuple(p.split("_"))]] for p in PATHWAYS])
        assert self.pre.shape == (len(FAN_IN), CELLS, 2)
        self.v = rng.uniform(*V0_RANGE, (3, CELLS))
        self.g = {p: steady_gates(p, self.v[i]) for i, p in enumerate(POPULATIONS)}
        self.S, self.z = np.zeros((2, CELLS)), np.zeros(CELLS)
        self.bias = np.array([I_APP[state][p] for p in POPULATIONS]) + np.array([0.0, i_str_gpe, I_STR_GPI])
        self.cortex, self.g_min, self.cortex_hz = g_min is not None, float(g_min or 0.0), float(cortex_hz or 0.0)
        self.u_reading = U_READINGS.index(u_reading)
        self.k = 0

    @property
    def t_ms(self) -> float:
        return self.k * self.dt

    def step(self, n_steps: int) -> dict:
        """Advance `n_steps` steps. Returns `v` [population, cell, sample], mV, one sample every `record_ms`,
        and `spikes`, {population: (times ms, cell)}, upward crossings of -10 mV."""
        volts = np.empty((3, CELLS, (self.k + n_steps) // self.every - self.k // self.every))
        cap = int(3 * CELLS * (n_steps * self.dt * 2.0 + 10.0))       # 2 spikes a ms a cell
        spk_t, spk_i = np.empty(cap), np.empty(cap, dtype=np.int64)
        c = _run(n_steps, self.dt, self.k, self.v, self.g["stn"], self.g["gpe"], self.g["gpi"], self.S, self.z, self.pre,
                 self.bias, self.cortex, self.g_min, self.cortex_hz, self.u_reading, self.every, volts,
                 spk_t, spk_i)
        self.k += n_steps
        if c > cap:
            raise RuntimeError("more spikes than the buffer holds")
        if not np.isfinite(self.v).all():
            raise FloatingPointError("the network diverged (non-finite voltage)")
        t, i = spk_t[:c], spk_i[:c]
        return {"v": volts, "spikes": {p: (t[i // CELLS == q], i[i // CELLS == q] - q * CELLS)
                                       for q, p in enumerate(POPULATIONS)}}
