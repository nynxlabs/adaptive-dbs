"""The spiking network: Eq. 1-6 of Lindahl & Hellgren Kotaleski 2016, compiled for speed.

Up to 80,000 cells and 54 million synapses on one core:

- cells sit in flat arrays, population by population, and are stepped in blocks that fit the cache;
- each population has one conductance per distinct decay time and reversal potential, which decays by
  its exact factor, so the Runge-Kutta stages only evaluate V and the recovery current;
- all synapses of a projection share their delay, so a spike waits in a ring of spike lists;
- the Tsodyks state (Eq. 5, 6) depends only on the axon and the projection. It's kept per axon and
  updated, with the exact solution between spikes, when the spike arrives;
- Poisson input is drawn as one count per population and dealt to random cells, which has the same
  distribution as one independent train per cell.

One step, from t to t + dt: spikes due at t arrive, the cells move, those at the peak spike and reset.
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np
from numba import njit

from .params import (
    CELLS, EXTERNAL, FSN_REACH, MOD_HZ, MSN_REACH, POPS, SD_C, SD_VT, STN_A_BELOW, TI_TO_FSN, NetworkParams, Numerics,
)

_MODEL = {"quad": 0, "fsn": 1, "adex": 2, "stn": 3, "fsn_above": 4}
_BLOCK = 1024


def _model_id(model: str, params: NetworkParams) -> int:
    return _MODEL["fsn_above" if model == "fsn" and params.fsn_recovery == "above" else model]


# ---------------------------------------------------------------- cells


@njit(cache=True, nogil=True, error_model="numpy")
def _slope(model, v, w, G, GE, I, rC, vr, vt, a, b, k, vb, gL, dT, rtw):
    """(dV/dt, dw/dt): Eq. 1 (models 0, 1 and 4) and Eq. 2 (models 2 and 3)."""
    if model <= 1 or model == 4:
        dv = (k * (v - vr) * (v - vt) - w + I + GE - G * v) * rC
        if model == 0:
            return dv, a * (b * (v - vr) - w)
        x = v - vb
        on = x < 0.0 if model == 1 else x > 0.0             # which side of v_b
        return dv, a * ((b * x * x * x if on else 0.0) - w)
    dv = (-gL * (v - vr) + gL * dT * np.exp((v - vt) / dT) - w + I + GE - G * v) * rC
    if model == 3 and v >= STN_A_BELOW:
        a = 0.0
    return dv, (a * (v - vr) - w) * rtw


@njit(cache=True, nogil=True, error_model="numpy")
def _move(model, v, w, G, GE, I, h, rC, vr, vt, vp, a, b, k, vb, gL, dT, rtw):
    """One Runge-Kutta 4 step of a block. `G`, `GE` hold the summed conductance and conductance x
    reversal at the start, middle and end of the step. V is held at the peak inside a step."""
    q = 0.5 * h
    for i in range(len(v)):
        v0, w0, r, t = v[i], w[i], rC[i], vt[i]
        a1, b1 = _slope(model, v0, w0, G[0, i], GE[0, i], I, r, vr, t, a, b, k, vb, gL, dT, rtw)
        a2, b2 = _slope(model, min(v0 + q * a1, vp), w0 + q * b1, G[1, i], GE[1, i], I, r, vr, t, a, b, k, vb, gL, dT, rtw)
        a3, b3 = _slope(model, min(v0 + q * a2, vp), w0 + q * b2, G[1, i], GE[1, i], I, r, vr, t, a, b, k, vb, gL, dT, rtw)
        a4, b4 = _slope(model, min(v0 + h * a3, vp), w0 + h * b3, G[2, i], GE[2, i], I, r, vr, t, a, b, k, vb, gL, dT, rtw)
        v[i] = v0 + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        w[i] = w0 + h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)


@njit(cache=True, nogil=True, error_model="numpy")
def _move_quad(side, L, B, I, h, vr, vp, a, b, k, vb):
    """`_move` for Eq. 1, the 97% of cells in the striatum. Everything a cell needs sits in one flat
    buffer, rows of `_BLOCK` numbers (V, u, 1/C, v_th, G x 3, GE x 3), which the compiler vectorizes.
    `side`: 0 for MSNs, -1 for an FSN whose cubic term acts below v_b, 1 for one where it acts above."""
    n, q, h6 = _BLOCK, 0.5 * h, h / 6.0
    lin, cub = (0.0, b * side) if side else (b, 0.0)
    for i in range(L):
        v0, w0, r, t = B[i], B[i + n], B[i + 2 * n], B[i + 3 * n]
        G0, G1, G2 = B[i + 4 * n], B[i + 5 * n], B[i + 6 * n]
        E0, E1, E2 = I + B[i + 7 * n], I + B[i + 8 * n], I + B[i + 9 * n]
        x = v0
        d = side * (x - vb)
        d = d if d > 0.0 else 0.0
        a1 = (k * (x - vr) * (x - t) - w0 + E0 - G0 * x) * r
        b1 = a * (lin * (x - vr) + cub * d * d * d - w0)
        x, y = v0 + q * a1, w0 + q * b1
        x = x if x < vp else vp
        d = side * (x - vb)
        d = d if d > 0.0 else 0.0
        a2 = (k * (x - vr) * (x - t) - y + E1 - G1 * x) * r
        b2 = a * (lin * (x - vr) + cub * d * d * d - y)
        x, y = v0 + q * a2, w0 + q * b2
        x = x if x < vp else vp
        d = side * (x - vb)
        d = d if d > 0.0 else 0.0
        a3 = (k * (x - vr) * (x - t) - y + E1 - G1 * x) * r
        b3 = a * (lin * (x - vr) + cub * d * d * d - y)
        x, y = v0 + h * a3, w0 + h * b3
        x = x if x < vp else vp
        d = side * (x - vb)
        d = d if d > 0.0 else 0.0
        a4 = (k * (x - vr) * (x - t) - y + E2 - G2 * x) * r
        b4 = a * (lin * (x - vr) + cub * d * d * d - y)
        B[i] = v0 + h6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        B[i + n] = w0 + h6 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)


@njit(cache=True, nogil=True, error_model="numpy")
def _tsodyks(s, gap, U, t_rec, t_fac, t_syn):
    """Eq. 5, 6: move the axon's (u, x, y) over `gap` ms, then one spike. Returns u x, the resources
    it makes active; u jumps before it is used, or a rested synapse would pass nothing."""
    es, er = np.exp(-gap / t_syn), np.exp(-gap / t_rec)
    u, x, y = s[0], s[1], s[2]
    z = 1.0 - x - y
    A = y * t_rec / (t_syn - t_rec)
    z = (z - A) * er + A * es
    y = y * es
    x = 1.0 - y - z
    u = u * np.exp(-gap / t_fac) if t_fac > 0.0 else 0.0
    u += U * (1.0 - u)
    r = u * x
    s[0], s[1], s[2] = u, x - r, y + r
    return r


# ---------------------------------------------------------------- wiring


@njit(cache=True)
def _wire(rng, n_pre, n_post, k, reach, first, two_channels, same):
    """`k` sources for every target. Returns CSR rows by source.

    reach > 0: only the `reach` sources nearest on a ring. first: only sources 0 ... first - 1.
    two_channels: only sources of the target's own channel (cell number modulo 2). same: a cell never
    contacts itself. Sources are distinct if there are enough of them, else drawn with replacement.
    """
    src = np.empty(n_post * k, np.int32)
    pool = np.empty(max(reach, n_pre), np.int64)
    ptr = np.zeros(n_pre + 1, np.int64)
    for j in range(n_post):
        if reach > 0:
            m, at = reach, (j * n_pre) // n_post - reach // 2
            for z in range(m):
                pool[z] = (at + z) % n_pre
        else:
            m = 0
            for i in range(j % 2 if two_channels else 0, first, 2 if two_channels else 1):
                pool[m] = i
                m += 1
        if same:
            for z in range(m):
                if pool[z] == j:
                    m -= 1
                    pool[z] = pool[m]
                    break
        for q in range(k):
            if m >= k:
                z = q + int(rng.random() * (m - q))
                pool[q], pool[z] = pool[z], pool[q]
                i = pool[q]
            else:
                i = pool[int(rng.random() * m)]
            src[j * k + q] = i
            ptr[i + 1] += 1
    for i in range(n_pre):
        ptr[i + 1] += ptr[i]
    fill, tgt = ptr[:-1].copy(), np.empty(n_post * k, np.int32)
    for e in range(len(src)):
        tgt[fill[src[e]]] = e // k
        fill[src[e]] += 1
    return ptr, tgt


# ---------------------------------------------------------------- the loop

Cells = namedtuple("Cells", "model off rC vt vr vp vreset a b k vb gL dT rtw Ie jump silent ch0 ch_off half E nmda mg stn_rule")
Wiring = namedtuple("Wiring", "pre post g delay chan start ptr tgt plastic st0 U trec tfac tsyn")
Inputs = namedtuple("Inputs", "rate amp delay g_ampa ch_ampa g_nmda ch_nmda hz")
State = namedtuple("State", "v w g syn last ring_n ring_i")


@njit(cache=True, nogil=True, error_model="numpy")
def _advance(step0, n_steps, dt, st, c, wr, ext, inject, bo, bcells, bpop, bextra, rng, out_t, out_i):
    """`n_steps` steps from step `step0`; writes every spike (step, cell) and returns how many.
    `bextra[k]` adds a share of population `bpop[k]`'s input rate to the cells bcells[bo[k]:bo[k + 1]]."""
    P, R, m_out = len(c.off) - 1, st.ring_n.shape[0], 0
    B = np.empty(10 * _BLOCK)           # one block's V, u, 1/C, threshold and conductances: see `_move_quad`
    G, GE = B[4 * _BLOCK:7 * _BLOCK].reshape(3, _BLOCK), B[7 * _BLOCK:].reshape(3, _BLOCK)
    for n in range(n_steps):
        s = step0 + n
        # spikes that arrive now
        for q in range(len(wr.pre)):
            r, pre = (s - wr.delay[q]) % R, wr.pre[q]
            g = st.g[wr.chan[q]:]
            for m in range(st.ring_n[r, pre]):
                i = st.ring_i[r, c.off[pre] + m]
                w = wr.g[q]
                if wr.plastic[q]:
                    e = wr.st0[q] + i
                    w *= _tsodyks(st.syn[e], (s - st.last[e]) * dt, wr.U[q], wr.trec[q], wr.tfac[q], wr.tsyn[q])
                    st.last[e] = s
                for z in range(wr.ptr[wr.start[q] + i], wr.ptr[wr.start[q] + i + 1]):
                    g[wr.tgt[z]] += w
        # external input
        for p in range(P):
            a0, size = c.off[p], c.off[p + 1] - c.off[p]
            f = 1.0
            if ext.amp[p] > 0.0:
                half = int(np.floor(2.0 * ext.hz * (s * dt - ext.delay[p]) / 1000.0 + 1e-9))
                f = 1.0 + ext.amp[p] if half % 2 == 0 else 1.0 - ext.amp[p]
            lam = ext.rate[p] * f * dt / 1000.0
            for _ in range(rng.poisson(lam * size)):
                i = int(rng.random() * size)
                st.g[ext.ch_ampa[p] + i] += ext.g_ampa[p]
                if ext.g_nmda[p] > 0.0:
                    st.g[ext.ch_nmda[p] + i] += ext.g_nmda[p]
            for b in range(len(bpop)):
                if bpop[b] == p and bo[b + 1] > bo[b]:
                    for _ in range(rng.poisson(lam * bextra[b] * (bo[b + 1] - bo[b]))):
                        i = bcells[bo[b] + int(rng.random() * (bo[b + 1] - bo[b]))]
                        st.g[ext.ch_ampa[p] + i] += ext.g_ampa[p]
                        if ext.g_nmda[p] > 0.0:
                            st.g[ext.ch_nmda[p] + i] += ext.g_nmda[p]
        # cells
        r = (s + 1) % R
        for p in range(P):
            st.ring_n[r, p] = 0
            if c.silent[p]:                                 # its conductances still decay
                for ch in range(c.ch0[p], c.ch0[p + 1]):
                    st.g[c.ch_off[ch]:c.ch_off[ch] + c.off[p + 1] - c.off[p]] *= c.half[ch] * c.half[ch]
                continue
            a0, size, model, fired = c.off[p], c.off[p + 1] - c.off[p], c.model[p], 0
            for lo in range(0, size, _BLOCK):
                hi = min(lo + _BLOCK, size)
                L = hi - lo
                v, w = st.v[a0 + lo:a0 + hi], st.w[a0 + lo:a0 + hi]
                B[4 * _BLOCK:] = 0.0
                for ch in range(c.ch0[p], c.ch0[p + 1]):
                    g, half, E = st.g[c.ch_off[ch] + lo:c.ch_off[ch] + hi], c.half[ch], c.E[ch]
                    if c.nmda[ch]:                          # Eq. 4, with V at the start of the step; E is 0
                        k0, k1 = c.mg / 3.57, half * half
                        for i in range(L):
                            y = g[i] / (1.0 + k0 * np.exp(-0.062 * v[i]))
                            B[i + 4 * _BLOCK] += y
                            B[i + 5 * _BLOCK] += y * half
                            B[i + 6 * _BLOCK] += y * k1
                            g[i] *= k1
                    else:
                        for i in range(L):
                            x = g[i]
                            y = x * half
                            z = y * half
                            B[i + 4 * _BLOCK] += x
                            B[i + 5 * _BLOCK] += y
                            B[i + 6 * _BLOCK] += z
                            B[i + 7 * _BLOCK] += x * E
                            B[i + 8 * _BLOCK] += y * E
                            B[i + 9 * _BLOCK] += z * E
                            g[i] = z
                if model <= 1 or model == 4:
                    B[:L], B[_BLOCK:_BLOCK + L] = v, w
                    B[2 * _BLOCK:2 * _BLOCK + L], B[3 * _BLOCK:3 * _BLOCK + L] = c.rC[a0 + lo:a0 + hi], c.vt[a0 + lo:a0 + hi]
                    _move_quad(-1.0 if model == 1 else 1.0 if model == 4 else 0.0, L, B, c.Ie[p] + inject[p], dt, c.vr[p], c.vp[p], c.a[p], c.b[p], c.k[p], c.vb[p])
                    v[:], w[:] = B[:L], B[_BLOCK:_BLOCK + L]
                else:
                    _move(model, v, w, G, GE, c.Ie[p] + inject[p], dt, c.rC[a0 + lo:a0 + hi], c.vr[p], c.vt[a0 + lo:a0 + hi],
                          c.vp[p], c.a[p], c.b[p], c.k[p], c.vb[p], c.gL[p], c.dT[p], c.rtw[p])
                for i in range(L):
                    if v[i] >= c.vp[p]:
                        v[i] = c.vreset[p]
                        if model == 3 and c.stn_rule and w[i] < 0.0:        # the reset rule of "The STN neuron model"
                            v[i] += max(w[i] - 15.0, 20.0)
                        w[i] += c.jump[p]
                        st.ring_i[r, a0 + fired] = lo + i
                        fired += 1
                        if m_out == len(out_t):
                            return -1
                        out_t[m_out], out_i[m_out] = s + 1, a0 + lo + i
                        m_out += 1
            st.ring_n[r, p] = fired
    return m_out


class Network:
    """One realization: wiring, cell spread, start and random streams, all from `seed`."""

    def __init__(self, params: NetworkParams, numerics: Numerics | None = None, seed: int = 0):
        self.params, self.seed = params, seed
        self.numerics = numerics = numerics or Numerics()
        dt = numerics.dt_ms
        wire, spread, start, pools, self._rng = (
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5))
        sizes = params.sizes()
        self.sizes = np.array([sizes[p] for p in POPS])
        self.off = off = np.concatenate([[0], np.cumsum(self.sizes)])
        N, cells = int(off[-1]), [CELLS[p] for p in POPS]
        mine = [params.cell(p) for p in POPS]
        self.rows = rows = params.projections()

        # one conductance per distinct (decay, reversal, NMDA) of a population
        chans: list[dict] = [{} for _ in POPS]
        for p, name in enumerate(POPS):
            x = EXTERNAL[name]
            chans[p][(x.tau_ampa, 0.0, False)] = 0
            if x.g_nmda:
                chans[p][(x.tau_nmda, 0.0, True)] = 0
        for q in rows:
            chans[POPS.index(q.post)].setdefault((q.tau, q.e_rev, False), 0)
        flat, ch0, ch_off, at = [], [0], [], 0
        for p, d in enumerate(chans):
            for key in d:
                d[key] = at
                flat.append(key)
                ch_off.append(at)
                at += int(self.sizes[p])
            ch0.append(len(flat))

        def col(name):
            return np.array([float(getattr(c, name)) for c in cells])

        C = np.concatenate([c.C * (1 + SD_C * spread.standard_normal(n)) for c, n in zip(cells, self.sizes)])
        C = np.maximum(C, 0.2 * np.repeat(col("C"), self.sizes))        # five or more SDs out: never in practice
        vt = np.concatenate([c.v_t + SD_VT * spread.standard_normal(n) for c, n in zip(cells, self.sizes)])
        quad = np.array([c.model in ("quad", "fsn") for c in cells])
        self._cells = Cells(
            np.array([_model_id(c.model, params) for c in cells]), off, 1.0 / C, vt, np.array([m["v_rest"] for m in mine]),
            col("v_peak"), col("v_reset"), col("a"), col("b"), col("k"), col("v_b"), col("g_L"), col("delta_T"),
            1.0 / col("tau_w"), col("I_e"), np.where(quad, [m["d"] for m in mine], col("b")),
            np.array([p in params.silent for p in POPS]), np.array(ch0), np.array(ch_off),
            np.exp(-0.5 * dt / np.array([k[0] for k in flat])), np.array([k[1] for k in flat]),
            np.array([k[2] for k in flat]), params.mg_mM, params.stn_reset_rule)

        x = [EXTERNAL[p] for p in POPS]
        f_ext = [params.ext_factor.get(p, 1.0) for p in POPS]
        self._ext = Inputs(
            np.array([e.rate[params.state] * f for e, f in zip(x, f_ext)], float),
            np.array([e.mod[params.state] if params.modulated else 0.0 for e in x]),
            np.array([params.ext_delay.get(p, e.delay) for p, e in zip(POPS, x)]),
            np.array([e.g_ampa * params.dopamine_factor("ampa", p) for p, e in zip(POPS, x)]),
            np.array([d[(e.tau_ampa, 0.0, False)] for d, e in zip(chans, x)]),
            np.array([e.g_nmda * params.dopamine_factor("nmda", p) for p, e in zip(POPS, x)]),
            np.array([d.get((e.tau_nmda, 0.0, True), 0) for d, e in zip(chans, x)]), MOD_HZ[params.state])

        ptrs, tgts, starts, st0, base, at, n_syn = [], [], [], [], 0, 0, 0
        for q in rows:
            ptr, tgt = self._connect(wire, q, sizes)
            ptrs.append(ptr + at)
            tgts.append(tgt)
            starts.append(base)
            base, at = base + len(ptr), at + len(tgt)
            st0.append(n_syn)
            n_syn += sizes[q.pre] if q.stp else 0
        steps = [round(q.delay / dt) for q in rows]
        if any(abs(k * dt - q.delay) > 1e-6 for k, q in zip(steps, rows)):
            raise ValueError("a delay isn't a whole number of steps")
        stp = np.array([q.stp or (0.0, 1.0, 0.0) for q in rows])
        self._wiring = Wiring(
            np.array([POPS.index(q.pre) for q in rows]), np.array([POPS.index(q.post) for q in rows]),
            np.array([q.g for q in rows]), np.array(steps),
            np.array([chans[POPS.index(q.post)][(q.tau, q.e_rev, False)] for q in rows]), np.array(starts),
            np.concatenate(ptrs), np.concatenate(tgts), np.array([q.stp is not None for q in rows]), np.array(st0),
            stp[:, 0].copy(), stp[:, 1].copy(), stp[:, 2].copy(), np.array([q.tau for q in rows]))

        lo, hi = np.repeat([m["v_rest"] for m in mine], self.sizes), np.repeat(col("v_t"), self.sizes)
        syn = np.zeros((n_syn, 3))
        syn[:, 1] = 1.0
        ring = max(steps) + 1
        self._state = State(lo + (hi - lo) * start.random(N), np.zeros(N), np.zeros(sum(len(d) * n for d, n in zip(chans, self.sizes))),
                            syn, np.zeros(n_syn, np.int64), np.zeros((ring, len(POPS)), np.int64), np.zeros((ring, N), np.int32))
        self._order = {p: pools.permutation(sizes[p]) for p in ("D1", "D2")}      # who joins an action pool first
        self.step = 0

    def _connect(self, rng, q, sizes):
        n_pre, n_post = sizes[q.pre], sizes[q.post]
        reach, first = 0, n_pre
        if q.post in ("D1", "D2") and q.pre in ("D1", "D2"):
            reach = min(MSN_REACH // 2, n_pre)                                      # half of the 2800 are of each type
        elif q.post in ("D1", "D2") and q.pre == "FSN":
            reach = min(max(1, round(FSN_REACH / 2 * n_pre / n_post)), n_pre)       # FSNs that have this cell in reach
        elif q.name == "TI-FSN":
            first = max(1, round(TI_TO_FSN * n_pre))
        pathway = {"D1": ("D1-SNr",), "D1+D2": ("D1-SNr", "D2-TI", "TI-SNr"), "": ()}[self.params.channels]
        return _wire(rng, n_pre, n_post, q.fan_in, reach, first, q.name in pathway, q.pre == q.post)

    @property
    def t_ms(self) -> float:
        return self.step * self.numerics.dt_ms

    @property
    def n_synapses(self) -> int:
        return len(self._wiring.tgt)

    def out_targets(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(row pointers, targets) of a projection, by source cell."""
        w, k = self._wiring, [q.name for q in self.rows].index(name)
        ptr = w.ptr[w.start[k]:w.start[k] + self.sizes[w.pre[k]] + 1]
        return ptr - ptr[0], w.tgt[ptr[0]:ptr[-1]]

    def pool(self, pop: str, channel: int, share: float) -> np.ndarray:
        """`share` of the striatal cells of one action channel, which is half of the population."""
        mine = self._order[pop][self._order[pop] % 2 == channel]
        return np.sort(mine[:round(share * len(mine))])

    def advance(self, ms: float, inject: dict[str, float] | None = None,
                bursts: list[tuple[str, np.ndarray, float]] = ()) -> tuple[np.ndarray, np.ndarray]:
        """Simulate `ms`. `inject`: a constant current per population, pA. `bursts`: (population,
        cells, factor), cells whose external rate is `factor` (1 or more) times the normal one.
        Returns every spike as (time in ms, cell number in the flat order of `POPS`)."""
        dt = self.numerics.dt_ms
        n = round(ms / dt)
        current = np.array([(inject or {}).get(p, 0.0) for p in POPS])
        if any(f < 1 for _, _, f in bursts):
            raise ValueError("a burst's factor must be 1 or more")
        bo = np.concatenate([[0], np.cumsum([len(c) for _, c, _ in bursts])]).astype(np.int64)
        bcells = np.concatenate([np.zeros(0, np.int64), *(c for _, c, _ in bursts)]).astype(np.int64)
        bpop = np.array([POPS.index(p) for p, _, _ in bursts], np.int64)
        extra = np.array([f - 1.0 for _, _, f in bursts], float)
        parts = []
        while n > 0:
            k = min(n, 500)
            cap = int(self.off[-1] * k * dt) + 1000                     # 1000 spikes a second in every cell
            t, i = np.empty(cap, np.int64), np.empty(cap, np.int32)
            m = _advance(self.step, k, dt, self._state, self._cells, self._wiring, self._ext, current, bo, bcells, bpop,
                         extra, self._rng, t, i)
            if m < 0:
                raise FloatingPointError("the network fires at more than 1000 Hz")
            parts.append((t[:m] * dt, i[:m].copy()))
            self.step += k
            n -= k
        if not np.isfinite(self._state.v).all():
            raise FloatingPointError("a membrane potential is no longer finite")
        return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])) if parts else (np.zeros(0), np.zeros(0, np.int32))


def isolated_cell_rate(pop: str, current: float | None = None, t_ms: float = 5000.0, dt: float = 0.1,
                       params: NetworkParams = NetworkParams(), start: str = "firing", g_ex: float = 0.0) -> float:
    """Steady rate (Hz) of one mean cell without synaptic input, from its last two spikes; `g_ex` adds a
    constant excitatory conductance (nS, reversal 0).

    `start`: "firing" begins 10 mV above the spike threshold, "rest" at rest. A TA cell at its
    injected current can do either for ever, silence or 8 Hz, so the start decides."""
    c, own = CELLS[pop], params.cell(pop)
    I = c.I_e if current is None else current
    v = np.array([{"firing": c.v_t + 10.0, "rest": own["v_rest"]}[start]])
    w, G, GE = np.zeros(1), np.full((3, 1), g_ex), np.zeros((3, 1))
    jump, times = own["d"] if c.model in ("quad", "fsn") else c.b, []
    for n in range(round(t_ms / dt)):
        _move(_model_id(c.model, params), v, w, G, GE, I, dt, np.array([1 / c.C]), own["v_rest"], np.array([c.v_t]),
              c.v_peak, c.a, c.b, c.k, c.v_b, c.g_L, c.delta_T, 1 / c.tau_w)
        if v[0] >= c.v_peak:
            v[0], times = c.v_reset, [*times[-1:], (n + 1) * dt]
            w[0] += jump
    return 1000.0 / (times[1] - times[0]) if len(times) == 2 and t_ms - times[1] < 2 * (times[1] - times[0]) else 0.0
