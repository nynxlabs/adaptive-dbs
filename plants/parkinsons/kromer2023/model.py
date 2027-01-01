"""The equations of Kromer, Bokil & Tass (2023), §2.1-2.3, integrated by Euler-Maruyama.

STN cells (Eq. 2) and GPe cells (Eq. 1) are adaptive quadratic integrate-and-fire neurons with exponential
synapses (Eq. 3-8). Cortex and striatum are Poisson spike generators. A cortical pulse makes each cortical
cell spike with a probability that falls with its distance from the stimulated site (Eq. 10), and each such
spike sets off a response in the nearest striatal cell 10.5 ms later (Eq. 11-12).

Order of one step from t to t + h: generator spikes at t; synaptic arrivals due at t; one Euler step of
everything; cells past their peak are reset, and those spikes are stamped t + h (§2.3: reset times are the
spike times).
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from .params import (C_REL_SD, DELAY, DT_MS, E_REV, G, GPE, HZ, MG, MSN_RESPONSE, MU_SCALE, N_CELLS, NMDA_SHARE,
                     R_CTX_HZ, R_MSN_HZ, SIGMA_S, STN, TAU)
from .wiring import Wiring

POPS = ("ctx", "msn", "stn", "gpe")
RAMPS = ("scaled", "literal")
_NEVER = -(1 << 60)


def stim_profile(s: np.ndarray, site: float, sigma: float = SIGMA_S) -> np.ndarray:
    """Eq. 10: the probability that a cortical cell at `s` spikes when `site` is stimulated."""
    return 1.0 / (1.0 + ((s - site) / sigma) ** 2)


@nb.njit(cache=True)
def msn_rate(t, literal, r_msn):
    """Eq. 12: spike rate (1/ms) of a striatal cell `t` ms after the cortical spike's signal reaches it.

    We take the ramp of the third branch as a share of r_MSN, so that it climbs back to baseline; `literal`
    takes it as a rate per ms.
    """
    if t <= 0.0:
        return r_msn
    if t < 2.0 * MU:
        return ETA * math.exp(-((t - MU) ** 2) / (2.0 * SIGMA ** 2))
    if t < 2.0 * MU + T_START:
        return 0.0
    if t < 2.0 * MU + T_END:
        ramp = (t - T_START) / (T_END - T_START)
        return ramp if literal else ramp * r_msn
    return r_msn


ETA, MU, SIGMA = MSN_RESPONSE["eta"], MSN_RESPONSE["mu"], MSN_RESPONSE["sigma"]
T_START, T_END = MSN_RESPONSE["t_start"], MSN_RESPONSE["t_end"]


@nb.njit(cache=True)
def stn_step(v, u1, u2, current, C, dt, noise, p):
    """One step of Eq. 2 and its reset, in place; returns which cells spiked. `noise`: standard normals."""
    k, vr, vr2, vt, w, a, b, a2, b2, vpeak, c, d, d2, theta = p
    amp = math.sqrt(2.0 * theta * dt)
    out = np.zeros(len(v), dtype=np.bool_)
    for i in range(len(v)):
        x = v[i]
        dv = (k * (x - vr) * (x - vt) - u1[i] - w * u2[i] + current[i]) / C[i]
        g = b2 * (x - vr2) if x <= vr2 else 0.0
        v[i] = x + dt * dv + amp * noise[i]
        u1[i] += dt * a * (b * (x - vr) - u1[i])
        u2[i] += dt * a2 * (g - u2[i])
        push = u2[i] / (w * abs(u2[i]) + 1.0 / w) if w > 0.0 else 0.0
        if v[i] > vpeak + push:
            v[i] = c - push
            u1[i] += d
            u2[i] += d2
            out[i] = True
    return out


@nb.njit(cache=True)
def gpe_step(v, u1, current, C, dt, noise, p):
    """One step of Eq. 1 and its reset, in place; returns which cells spiked."""
    k, vr, vt, a, b, vpeak, c, d, theta = p
    amp = math.sqrt(2.0 * theta * dt)
    out = np.zeros(len(v), dtype=np.bool_)
    for i in range(len(v)):
        x = v[i]
        v[i] = x + dt * (k * (x - vr) * (x - vt) - u1[i] + current[i]) / C[i] + amp * noise[i]
        u1[i] += dt * a * (b * (x - vr) - u1[i])
        if v[i] > vpeak:
            v[i] = c
            u1[i] += d
            out[i] = True
    return out


@nb.njit(cache=True)
def _send(buf, slot, targets, i):
    for j in targets[i]:
        if j >= 0:
            buf[slot, j] += 1.0


@nb.njit(cache=True)
def _store(rec, count, pop, k, i):
    n = count[pop]
    if n < rec.shape[1]:
        rec[pop, n, 0], rec[pop, n, 1] = k, i
    count[pop] = n + 1


@nb.njit(cache=True, nogil=True)
def _advance(k0, m, dt, rng, stn, gpe, g_stn, g_gpe, C_stn, C_gpe, bufs, tg, trig, trig_n, onset, state, ctx_msn,
             weights, decay, p_stn, p_gpe, bias, rates, literal, poisson, pulse_at, pulse_p, rec, count):
    """`m` steps from step `k0`. `rec[pop]` gets (step, cell) pairs; `count[pop]` how many there were."""
    b_cs, b_mg, b_sg, b_gg, b_gs = bufs
    t_cs, t_mg, t_sg, t_gg, t_gs = tg
    d_cs, d_mg, d_sg, d_gg, d_gs, d_cm = decay[1]
    a_cs, n_cs, a_sg, n_sg, w_mg, w_gg, w_gs = weights
    q_a, q_rise, q_slow, q_gg, q_mg, q_gs = decay[0]
    n_stn, n_gpe, size, n_ctx, n_msn = len(C_stn), len(C_gpe), b_cs.shape[0], len(ctx_msn), len(onset)
    r_ctx, r_msn = rates
    peak = max(ETA, r_msn, (2.0 * MU + T_END - T_START) / (T_END - T_START) if literal else 0.0)
    busy_for = int(math.ceil((2.0 * MU + T_END) / dt)) + 1
    i_stn, i_gpe = np.empty(n_stn), np.empty(n_gpe)
    z_stn, z_gpe = np.empty(n_stn), np.empty(n_gpe)
    q = 0
    while q < len(pulse_at) and pulse_at[q] < k0:
        q += 1
    for k in range(k0, k0 + m):
        slot = k % size
        # cortex: background, then pulses
        for _ in range(rng.poisson(n_ctx * r_ctx * dt)):
            i = int(rng.random() * n_ctx)
            _send(b_cs, (k + d_cs) % size, t_cs, i)
            _store(rec, count, 0, k, i)
        while q < len(pulse_at) and pulse_at[q] == k:
            due = (k + d_cm) % len(trig_n)
            for i in range(n_ctx):
                if rng.random() < pulse_p[q, i]:
                    _send(b_cs, (k + d_cs) % size, t_cs, i)
                    _store(rec, count, 0, k, i)
                    if trig_n[due] < trig.shape[1]:
                        trig[due, trig_n[due]] = ctx_msn[i]
                        trig_n[due] += 1
            q += 1
        # striatum: a new signal replaces the response in progress
        due = k % len(trig_n)
        for j in range(trig_n[due]):
            onset[trig[due, j]] = k
            state[0] = k + busy_for
        trig_n[due] = 0
        top = peak if k < state[0] else r_msn
        for _ in range(rng.poisson(n_msn * top * dt)):
            i = int(rng.random() * n_msn)
            if k < state[0] and rng.random() * top >= msn_rate((k - onset[i]) * dt, literal, r_msn):
                continue
            _send(b_mg, (k + d_mg) % size, t_mg, i)
            _store(rec, count, 1, k, i)
        # arrivals
        for j in range(n_stn):
            x = b_cs[slot, j]
            g_stn[0, j] += a_cs * x
            g_stn[1, j] += n_cs * x
            g_stn[2, j] += n_cs * x
            g_stn[3, j] += w_gs * b_gs[slot, j]
            b_cs[slot, j] = b_gs[slot, j] = 0.0
        for j in range(n_gpe):
            x = b_sg[slot, j]
            g_gpe[0, j] += a_sg * x
            g_gpe[1, j] += n_sg * x
            g_gpe[2, j] += n_sg * x
            g_gpe[3, j] += w_gg * b_gg[slot, j]
            g_gpe[4, j] += w_mg * b_mg[slot, j]
            b_sg[slot, j] = b_gg[slot, j] = b_mg[slot, j] = 0.0
        # STN: Eq. 2 with Eq. 8
        if poisson[0] < 0.0:
            for j in range(n_stn):
                v = stn[0, j]
                block = 1.0 / (1.0 + MG_F * math.exp(-MG_S * v))
                i_stn[j] = ((g_stn[0, j] + block * (g_stn[1, j] - g_stn[2, j])) * (E_GLU - v)
                            + g_stn[3, j] * (E_GS - v) + bias[0])
                z_stn[j] = rng.standard_normal()
            fired = stn_step(stn[0], stn[1], stn[2], i_stn, C_stn, dt, z_stn, p_stn)
        else:
            fired = np.zeros(n_stn, dtype=np.bool_)
            for j in range(n_stn):
                fired[j] = rng.random() < poisson[0] * dt
        for j in range(n_stn):
            if fired[j]:
                _send(b_sg, (k + 1 + d_sg) % size, t_sg, j)
                _store(rec, count, 2, k + 1, j)
            g_stn[0, j] *= q_a
            g_stn[1, j] *= q_slow
            g_stn[2, j] *= q_rise
            g_stn[3, j] *= q_gs
        # GPe: Eq. 1 with Eq. 7
        if poisson[1] < 0.0:
            for j in range(n_gpe):
                v = gpe[0, j]
                block = 1.0 / (1.0 + MG_F * math.exp(-MG_S * v))
                i_gpe[j] = ((g_gpe[0, j] + block * (g_gpe[1, j] - g_gpe[2, j])) * (E_GLU - v)
                            + g_gpe[3, j] * (E_GG - v) + g_gpe[4, j] * (E_MG - v) + bias[1])
                z_gpe[j] = rng.standard_normal()
            fired = gpe_step(gpe[0], gpe[1], i_gpe, C_gpe, dt, z_gpe, p_gpe)
        else:
            fired = np.zeros(n_gpe, dtype=np.bool_)
            for j in range(n_gpe):
                fired[j] = rng.random() < poisson[1] * dt
        for j in range(n_gpe):
            if fired[j]:
                _send(b_gs, (k + 1 + d_gs) % size, t_gs, j)
                _send(b_gg, (k + 1 + d_gg) % size, t_gg, j)
                _store(rec, count, 3, k + 1, j)
            g_gpe[0, j] *= q_a
            g_gpe[1, j] *= q_slow
            g_gpe[2, j] *= q_rise
            g_gpe[3, j] *= q_gg
            g_gpe[4, j] *= q_mg


MG_F, MG_S = MG["factor"], MG["slope"]
E_GLU, E_GS, E_GG, E_MG = E_REV["glu"], E_REV["gpe_stn"], E_REV["gpe_gpe"], E_REV["msn_gpe"]


def stn_params(u2_off: bool = False) -> tuple:
    """`u2_off`: w = 0 in Eq. 2, an option of ours (README, What we chose)."""
    p = {**STN, "w": 0.0} if u2_off else STN
    return tuple(float(p[x]) for x in ("k", "vr", "vr2", "vt", "w", "a", "b", "a2", "b2", "vpeak", "c", "d", "d2",
                                       "theta"))


def gpe_params() -> tuple:
    return tuple(float(GPE[x]) for x in ("k", "vr", "vt", "a", "b", "vpeak", "c", "d", "theta"))


class Network:
    """One realization of the network, advanced in stretches of whole steps.

    `cell_rng` draws the capacitances; `noise_rng` everything that differs between trials on the same
    network: starting state, noise, generator spikes and which cortical cells a pulse fires.

    `conductances` overrides entries of Table 3 (nS, before `mu_scale`). `poisson` replaces a population's
    cells by Poisson generators, {"stn": Hz} or {"gpe": Hz}, as in the paper's tuning runs.
    """

    def __init__(self, wiring: Wiring, n_stn_gpe: int, cell_rng: np.random.Generator, noise_rng: np.random.Generator,
                 *, mu_scale: float = MU_SCALE, conductances: dict[str, float] | None = None,
                 poisson: dict[str, float] | None = None, msn_ramp: str = "scaled", u2_off: bool = False,
                 dt_ms: float = DT_MS):
        if msn_ramp not in RAMPS:
            raise ValueError(f"msn_ramp is one of {RAMPS}")
        g = {**G.get(n_stn_gpe, {}), **(conductances or {})}
        if missing := set(G[3]) - set(g):
            raise ValueError(f"no conductances for {n_stn_gpe} STN -> GPe connections: give {sorted(missing)}")
        if unknown := (set(g) - set(G[3])) | (set(poisson or {}) - {"stn", "gpe"}):
            raise ValueError(f"unknown keys {sorted(unknown)}")
        self.wiring, self.dt, self.rng, self.k = wiring, dt_ms, noise_rng, 0
        self.g = {p: mu_scale * x for p, x in g.items()}
        n = {p: len(x) for p, x in wiring.s.items()}
        self.C = {p: q["C"] * (1.0 + C_REL_SD * cell_rng.standard_normal(n[p])) for p, q in (("stn", STN), ("gpe", GPE))}
        # our choice: voltages uniform between rest and threshold, everything else 0
        self.stn = np.zeros((3, n["stn"]))
        self.gpe = np.zeros((2, n["gpe"]))
        self.stn[0] = noise_rng.uniform(STN["vr"], STN["vt"], n["stn"])
        self.gpe[0] = noise_rng.uniform(GPE["vr"], GPE["vt"], n["gpe"])
        self.g_stn, self.g_gpe = np.zeros((4, n["stn"])), np.zeros((5, n["gpe"]))
        steps = {p: round(x / dt_ms) for p, x in DELAY.items()}
        size = max(steps.values()) + 2
        self._bufs = tuple(np.zeros((size, n[p])) for p in ("stn", "gpe", "gpe", "gpe", "stn"))
        self._targets = tuple(np.ascontiguousarray(wiring.targets[p])
                              for p in ("ctx_stn", "msn_gpe", "stn_gpe", "gpe_gpe", "gpe_stn"))
        self._trig, self._trig_n = np.zeros((size, 4 * n["ctx"]), dtype=np.int64), np.zeros(size, dtype=np.int64)
        self._onset, self._busy = np.full(n["msn"], _NEVER, dtype=np.int64), np.array([-1], dtype=np.int64)
        self._weights = (self.g["ctx_stn"], NMDA_SHARE["ctx_stn"] * self.g["ctx_stn"], self.g["stn_gpe"],
                         NMDA_SHARE["stn_gpe"] * self.g["stn_gpe"], self.g["msn_gpe"], self.g["gpe_gpe"], self.g["gpe_stn"])
        keep = tuple(1.0 - dt_ms / x for x in (TAU["ctx_stn"], TAU["nmda_rise"], TAU["nmda_decay"], TAU["gpe_gpe"],
                                               TAU["msn_gpe"], TAU["gpe_stn"]))
        self._decay = (keep, tuple(steps[p] for p in ("ctx_stn", "msn_gpe", "stn_gpe", "gpe_gpe", "gpe_stn", "ctx_msn")))
        self._p = stn_params(u2_off), gpe_params()
        self._poisson = tuple((poisson or {}).get(p, -1.0 / HZ) * HZ for p in ("stn", "gpe"))
        self._literal = msn_ramp == "literal"

    @property
    def t_ms(self) -> float:
        return self.k * self.dt

    def run(self, ms: float, pulses: list[tuple[float, np.ndarray]] = ()) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Advance `ms`. `pulses`: (offset in ms from now, spike probability of each cortical cell), in time
        order. Returns {population: (spike times in ms on the network's clock, cells)}."""
        m = round(ms / self.dt)
        at = np.array([self.k + round(t / self.dt) for t, _ in pulses], dtype=np.int64)
        if len(at) and (at[0] < self.k or at[-1] >= self.k + m or (np.diff(at) < 0).any()):
            raise ValueError("pulses must fall inside this stretch, in order")
        n_ctx = len(self.wiring.ctx_msn)
        prob = np.array([p for _, p in pulses]) if len(at) else np.zeros((0, n_ctx))
        # room for 500 Hz from every cell; the striatum needs more if its ramp is taken literally
        most = max(n_ctx, len(self._onset) * (3 if self._literal else 1), len(self.C["gpe"]))
        rec = np.empty((4, int(most * (0.5 * ms + 5)) + 100, 2), dtype=np.int64)
        count = np.zeros(4, dtype=np.int64)
        _advance(self.k, m, self.dt, self.rng, self.stn, self.gpe, self.g_stn, self.g_gpe, self.C["stn"], self.C["gpe"],
                 self._bufs, self._targets, self._trig, self._trig_n, self._onset, self._busy, self.wiring.ctx_msn,
                 self._weights, self._decay, *self._p, (STN["bias"], GPE["bias"]), (R_CTX_HZ * HZ, R_MSN_HZ * HZ),
                 self._literal, self._poisson, at, prob, rec, count)
        if (count > rec.shape[1]).any():
            raise RuntimeError(f"more spikes than recorded: {dict(zip(POPS, count))}")
        if not (np.isfinite(self.stn).all() and np.isfinite(self.gpe).all()):
            raise FloatingPointError("the integration blew up")
        self.k += m
        return {p: (rec[i, :count[i], 0] * self.dt, rec[i, :count[i], 1].copy()) for i, p in enumerate(POPS)}
