"""The spiking network: Eq. 1-7 of Ahmadipour et al. 2026, compiled for speed.

What makes 13,872 cells and about 8.8 million synapses cheap enough for sweeps on one core:

- cells sit in flat arrays, population by population, and each population is stepped by one tight
  loop without branches, which the compiler vectorizes;
- conductances decay by a fixed factor, the exact solution of Eq. 5 and 6 between spikes, so the
  Runge-Kutta stages only evaluate V and w;
- all synapses of one projection share a delay, so a spike waits in a short ring of spike lists and
  is added straight to its targets when it's due: no per-cell delay buffers;
- the external input of a population is drawn as one Poisson count, then dealt to random cells,
  which has the same distribution as one independent Poisson train per cell;
- F and D depend only on a synapse's type and its axon's spikes, so they are kept per axon and type
  (408 x 3 values, not one pair per synapse) and updated only when that axon fires.

One step, from t to t + dt: spikes due at t arrive, Runge-Kutta moves V and w, cells above V_peak
spike and are reset.
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np
from numba import njit

from .params import CELLS, POPS, STP, STP_TYPES, NetworkParams, Numerics

_KIND = {"ex": 0, "in": 1, "rec": 2}
_MODEL = {"adex": 0, "quad": 1, "fsn": 2}
_STN = POPS.index("STN")


# ---------------------------------------------------------------- cells


@njit(cache=True, nogil=True, error_model="numpy")
def _step_quad(v, w, ge, gi, h, C, EL, Ein, Vth, Ie, a, tw, Vp, k, eh, ih):
    """Eq. 2, one step for a population."""
    q, h6, rC, rw = 0.5 * h, h / 6.0, 1.0 / C, 1.0 / tw
    for i in range(len(v)):
        v0, w0, e0, i0 = v[i], w[i], ge[i], gi[i]
        e1, i1 = e0 * eh, i0 * ih
        e2, i2 = e1 * eh, i1 * ih
        x = v0
        kv1 = (-e0 * x - i0 * (x - Ein) + k * (x - EL) * (x - Vth) - w0 + Ie) * rC
        kw1 = (-w0 + a * (x - EL)) * rw
        x = v0 + q * kv1
        x = x if x < Vp else Vp
        y = w0 + q * kw1
        kv2 = (-e1 * x - i1 * (x - Ein) + k * (x - EL) * (x - Vth) - y + Ie) * rC
        kw2 = (-y + a * (x - EL)) * rw
        x = v0 + q * kv2
        x = x if x < Vp else Vp
        y = w0 + q * kw2
        kv3 = (-e1 * x - i1 * (x - Ein) + k * (x - EL) * (x - Vth) - y + Ie) * rC
        kw3 = (-y + a * (x - EL)) * rw
        x = v0 + h * kv3
        x = x if x < Vp else Vp
        y = w0 + h * kw3
        kv4 = (-e2 * x - i2 * (x - Ein) + k * (x - EL) * (x - Vth) - y + Ie) * rC
        kw4 = (-y + a * (x - EL)) * rw
        v[i] = v0 + h6 * (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4)
        w[i] = w0 + h6 * (kw1 + 2.0 * kw2 + 2.0 * kw3 + kw4)
        ge[i], gi[i] = e2, i2


@njit(cache=True, nogil=True, error_model="numpy")
def _step_fsn(v, w, ge, gi, h, C, EL, Ein, Vth, Ie, a, tw, Vp, k, Vb, eh, ih):
    """Eq. 3: as Eq. 2, with a cubic drive on w below V_b and none above it."""
    q, h6, rC, rw = 0.5 * h, h / 6.0, 1.0 / C, 1.0 / tw
    for i in range(len(v)):
        v0, w0, e0, i0 = v[i], w[i], ge[i], gi[i]
        e1, i1 = e0 * eh, i0 * ih
        e2, i2 = e1 * eh, i1 * ih
        x = v0
        d = x - Vb
        d = d if d < 0.0 else 0.0
        kv1 = (-e0 * x - i0 * (x - Ein) + k * (x - EL) * (x - Vth) - w0 + Ie) * rC
        kw1 = (-w0 + a * d * d * d) * rw
        x = v0 + q * kv1
        x = x if x < Vp else Vp
        d = x - Vb
        d = d if d < 0.0 else 0.0
        y = w0 + q * kw1
        kv2 = (-e1 * x - i1 * (x - Ein) + k * (x - EL) * (x - Vth) - y + Ie) * rC
        kw2 = (-y + a * d * d * d) * rw
        x = v0 + q * kv2
        x = x if x < Vp else Vp
        d = x - Vb
        d = d if d < 0.0 else 0.0
        y = w0 + q * kw2
        kv3 = (-e1 * x - i1 * (x - Ein) + k * (x - EL) * (x - Vth) - y + Ie) * rC
        kw3 = (-y + a * d * d * d) * rw
        x = v0 + h * kv3
        x = x if x < Vp else Vp
        d = x - Vb
        d = d if d < 0.0 else 0.0
        y = w0 + h * kw3
        kv4 = (-e2 * x - i2 * (x - Ein) + k * (x - EL) * (x - Vth) - y + Ie) * rC
        kw4 = (-y + a * d * d * d) * rw
        v[i] = v0 + h6 * (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4)
        w[i] = w0 + h6 * (kw1 + 2.0 * kw2 + 2.0 * kw3 + kw4)
        ge[i], gi[i] = e2, i2


@njit(cache=True, nogil=True, error_model="numpy")
def _step_adex(v, w, ge, gi, gr, h, C, EL, Ein, Vth, Ie, a, tw, Vp, gL, dT, eh, ih, rh):
    """Eq. 1, with the exponential as exp((V - V_th) / delta_T)."""
    q, h6, rC, rw, rT = 0.5 * h, h / 6.0, 1.0 / C, 1.0 / tw, 1.0 / dT
    for i in range(len(v)):
        v0, w0 = v[i], w[i]
        e0, i0, r0 = ge[i], gi[i], gr[i]
        e1, i1, r1 = e0 * eh, i0 * ih, r0 * rh
        e2, i2, r2 = e1 * eh, i1 * ih, r1 * rh
        x = v0
        kv1 = (-gL * (x - EL) - e0 * x - (i0 + r0) * (x - Ein) + gL * dT * np.exp((x - Vth) * rT) - w0 + Ie) * rC
        kw1 = (-w0 + a * (x - EL)) * rw
        x = v0 + q * kv1
        x = x if x < Vp else Vp
        y = w0 + q * kw1
        kv2 = (-gL * (x - EL) - e1 * x - (i1 + r1) * (x - Ein) + gL * dT * np.exp((x - Vth) * rT) - y + Ie) * rC
        kw2 = (-y + a * (x - EL)) * rw
        x = v0 + q * kv2
        x = x if x < Vp else Vp
        y = w0 + q * kw2
        kv3 = (-gL * (x - EL) - e1 * x - (i1 + r1) * (x - Ein) + gL * dT * np.exp((x - Vth) * rT) - y + Ie) * rC
        kw3 = (-y + a * (x - EL)) * rw
        x = v0 + h * kv3
        x = x if x < Vp else Vp
        y = w0 + h * kw3
        kv4 = (-gL * (x - EL) - e2 * x - (i2 + r2) * (x - Ein) + gL * dT * np.exp((x - Vth) * rT) - y + Ie) * rC
        kw4 = (-y + a * (x - EL)) * rw
        v[i] = v0 + h6 * (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4)
        w[i] = w0 + h6 * (kw1 + 2.0 * kw2 + 2.0 * kw3 + kw4)
        ge[i], gi[i], gr[i] = e2, i2, r2


def derivatives(pop: str, v, w, ge, gi, gr=0.0):
    """(dV/dt, dw/dt) of Eq. 1-3 in plain NumPy: what the tests compare the compiled steps with."""
    c = CELLS[pop]
    syn = -ge * (v - c.E_ex) - (gi + gr) * (v - c.E_in)
    if c.model == "adex":
        dv = -c.g_L * (v - c.E_L) + syn + c.g_L * c.delta_T * np.exp((v - c.V_th) / c.delta_T) - w + c.I_e
        dw = -w + c.a * (v - c.E_L)
    else:
        dv = syn + c.k * (v - c.E_L) * (v - c.V_th) - w + c.I_e
        dw = -w + (np.where(v < c.V_b, c.a * (v - c.V_b) ** 3, 0.0) if c.model == "fsn" else c.a * (v - c.E_L))
    return dv / c.C, dw / c.tau_w


# ---------------------------------------------------------------- wiring


@njit(cache=True)
def _wire(rng, n_pre, n_post, p, same):
    """Each possible pair is connected with probability p, a cell never to itself (ours).
    Draws the gaps between connections instead of testing every pair. Returns CSR rows by source."""
    cap = int(n_pre * n_post * p + 10.0 * np.sqrt(n_pre * n_post * p) + 100)
    ptr = np.zeros(n_pre + 1, np.int64)
    tgt = np.empty(cap, np.int32)
    m, pos, total = 0, -1, n_pre * n_post
    lq = np.log1p(-p) if p < 1.0 else -np.inf
    while p > 0.0:
        pos += 1 + int(np.log1p(-rng.random()) / lq)
        if pos >= total:
            break
        i, j = pos // n_post, pos % n_post
        if same and i == j:
            continue
        tgt[m] = j
        m += 1
        ptr[i + 1] += 1
    for i in range(n_pre):
        ptr[i + 1] += ptr[i]
    return ptr, tgt[:m].copy()


Wiring = namedtuple("Wiring", "pre post kind delay w start ptr tgt plastic stype")
Cells = namedtuple("Cells", "model off C EL Ein Vth Ie Vr a b tw Vp gL dT k Vb eh ih rh ext w_ext")
State = namedtuple("State", "v w ge gi gr F D last ring_n ring_i fired")
Stp = namedtuple("Stp", "tF tD iF iD Fb after")


@njit(cache=True, nogil=True, error_model="numpy")
def _advance(step0, n_steps, dt, per_bin, st, c, wr, stp, pulse, n_stim, rank, p_ind, rng, rng_stim):
    """`n_steps` steps from step `step0`. Returns spikes per bin and population (cell bodies)."""
    P = len(c.off) - 1
    R = st.ring_n.shape[0]
    ax = c.off[P]                                    # the ring's extra columns: what STN axons carry
    s0, n_stn = c.off[P - 1], c.off[P] - c.off[P - 1]
    counts = np.zeros((n_steps // per_bin, P), np.int64)
    for n in range(n_steps):
        s = step0 + n
        # arrivals
        for q in range(len(wr.pre)):
            r = (s - wr.delay[q]) % R
            pre, post, kind, w = wr.pre[q], wr.post[q], wr.kind[q], wr.w[q]
            stn = pre == P - 1
            col = P if stn else pre
            base = ax if stn else c.off[pre]
            g = st.ge if kind == 0 else (st.gi if kind == 1 else st.gr)
            o = c.off[post]
            for m in range(st.ring_n[r, col]):
                i = st.ring_i[r, base + m]
                lo, hi = wr.ptr[wr.start[q] + i], wr.ptr[wr.start[q] + i + 1]
                if wr.plastic[q]:
                    for z in range(lo, hi):
                        g[o + wr.tgt[z]] += w * st.fired[r, i, wr.stype[z]]
                else:
                    for z in range(lo, hi):
                        g[o + wr.tgt[z]] += w
        for p in range(P):
            a, b = c.off[p], c.off[p + 1]
            for _ in range(rng.poisson(c.ext[p])):
                st.ge[a + int(rng.random() * (b - a))] += c.w_ext[p]
        # cells
        for p in range(P):
            a, b = c.off[p], c.off[p + 1]
            v, w, ge, gi = st.v[a:b], st.w[a:b], st.ge[a:b], st.gi[a:b]
            if c.model[p] == 0:
                _step_adex(v, w, ge, gi, st.gr[a:b], dt, c.C[p], c.EL[p], c.Ein[p], c.Vth[p], c.Ie[p], c.a[p],
                           c.tw[p], c.Vp[p], c.gL[p], c.dT[p], c.eh[p], c.ih[p], c.rh[p])
            elif c.model[p] == 1:
                _step_quad(v, w, ge, gi, dt, c.C[p], c.EL[p], c.Ein[p], c.Vth[p], c.Ie[p], c.a[p], c.tw[p],
                           c.Vp[p], c.k[p], c.eh[p], c.ih[p])
            else:
                _step_fsn(v, w, ge, gi, dt, c.C[p], c.EL[p], c.Ein[p], c.Vth[p], c.Ie[p], c.a[p], c.tw[p],
                          c.Vp[p], c.k[p], c.Vb[p], c.eh[p], c.ih[p])
        # spikes, at the end of the step
        r = (s + 1) % R
        for p in range(P):
            a, b, m = c.off[p], c.off[p + 1], 0
            Vp, Vr, jump = c.Vp[p], c.Vr[p], c.b[p]
            for i in range(a, b):
                if st.v[i] > Vp:
                    st.v[i] = Vr
                    st.w[i] += jump
                    st.ring_i[r, a + m] = i - a
                    m += 1
            st.ring_n[r, p] = m
            counts[n // per_bin, p] += m
        # what STN axons carry: their cell's spikes, or the stimulator's pulses instead
        m = 0
        for z in range(st.ring_n[r, P - 1]):
            i = st.ring_i[r, s0 + z]
            if rank[i] >= n_stim:
                st.ring_i[r, ax + m] = i
                m += 1
        if pulse[n]:
            for i in range(n_stn):
                if rank[i] < n_stim:
                    st.ring_i[r, ax + m] = i
                    m += 1
        elif p_ind > 0.0:
            for i in range(n_stn):
                if rank[i] < n_stim and rng_stim.random() < p_ind:
                    st.ring_i[r, ax + m] = i
                    m += 1
        st.ring_n[r, P] = m
        t = (s + 1) * dt
        for z in range(m):
            i = st.ring_i[r, ax + z]
            _spike_stp(st.F[i], st.D[i], t - st.last[i], stp, st.fired[r, i])
            st.last[i] = t
    return counts


@njit(cache=True, nogil=True, error_model="numpy")
def _spike_stp(F, D, gap, stp, out):
    """Eq. 7 at one spike, `gap` ms after the last one: F and D relax to 1, then jump. `out` gets
    D F for each synapse type, read before or after the jump (`Numerics.stp_order`)."""
    for k in range(len(F)):
        f = 1.0 + (F[k] - 1.0) * np.exp(-gap / stp.tF[k])
        d = 1.0 + (D[k] - 1.0) * np.exp(-gap / stp.tD[k])
        if not stp.after:
            out[k] = f * d
        f += f * (stp.iF[k] - 1.0) * (stp.Fb[k] - f) / (stp.Fb[k] - 1.0)
        d *= stp.iD[k]
        if stp.after:
            out[k] = f * d
        F[k], D[k] = f, d


def _stp(params: NetworkParams, numerics: Numerics) -> Stp:
    q = [STP[t] for t in STP_TYPES]
    return Stp(np.array([x.tau_F * params.tau_F_scale for x in q]), np.array([x.tau_D * params.tau_D_scale for x in q]),
               np.array([x.inc_F for x in q]), np.array([x.inc_D for x in q]), np.array([x.F_bound for x in q]),
               numerics.stp_order == "after")


class Network:
    """One realization: wiring, state and random streams, all from `seed`.

    The external input has its own stream, so networks with the same seed and dopamine level get the
    same input whatever the stimulation does. At another level the D2 rate shifts every later draw.
    """

    def __init__(self, params: NetworkParams, numerics: Numerics, seed: int):
        self.params, self.numerics, self.seed = params, numerics, seed
        wire, start, order, ext, stim = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5))
        self._ext, self._stim = ext, stim
        sizes = params.sizes()
        self.sizes = np.array([sizes[p] for p in POPS])
        off = np.concatenate([[0], np.cumsum(self.sizes)])
        N, n_stn, dt = int(off[-1]), sizes["STN"], numerics.dt_ms
        cells = [CELLS[p] for p in POPS]

        def col(name):
            return np.array([float(getattr(c, name)) for c in cells])

        self._cells = Cells(
            np.array([_MODEL[c.model] for c in cells]), off, col("C"), col("E_L"), col("E_in"), col("V_th"), col("I_e"),
            col("V_reset"), col("a"), col("b"), col("tau_w"), col("V_peak"), col("g_L"), col("delta_T"), col("k"),
            col("V_b"), *(np.exp(-0.5 * dt / col(t)) for t in ("tau_ex", "tau_in", "tau_rec")),
            np.array([params.rate_ext(p) * n * dt for p, n in zip(POPS, self.sizes)]), col("w_ext"))

        rows = params.projections()
        ptrs, tgts, types, plastic, starts, base, at = [], [], [], [], [], 0, 0
        for q in rows:
            ptr, tgt = _wire(wire, sizes[q.pre], sizes[q.post], q.p, q.pre == q.post)
            is_plastic = q.pre == "STN" and q.post in params.stp_onto
            kinds = np.array([STP_TYPES.index(t) for t in params.stp_types])
            types.append(kinds[wire.integers(len(kinds), size=len(tgt))] if is_plastic else np.zeros(len(tgt), np.int64))
            ptrs.append(ptr + at)
            tgts.append(tgt)
            plastic.append(is_plastic)
            starts.append(base)
            base += len(ptr)
            at += len(tgt)
        self.delays = np.array([numerics.delay_steps(q.delay) for q in rows])
        self._wiring = Wiring(
            np.array([POPS.index(q.pre) for q in rows]), np.array([POPS.index(q.post) for q in rows]),
            np.array([_KIND[q.kind] for q in rows]), self.delays, np.array([q.w for q in rows]), np.array(starts),
            np.concatenate(ptrs), np.concatenate(tgts), np.array(plastic), np.concatenate(types).astype(np.int8))
        self._stp = _stp(params, numerics)

        # the order in which axons are recruited as the stimulated fraction grows
        self.rank = np.empty(n_stn, np.int64)
        self.rank[order.permutation(n_stn)] = np.arange(n_stn)
        ring = int(self.delays.max()) + 1
        self.state = State(
            start.uniform(*numerics.v0_mV, N), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N),
            np.ones((n_stn, 3)), np.ones((n_stn, 3)), np.zeros(n_stn), np.zeros((ring, len(POPS) + 1), np.int64),
            np.zeros((ring, N + n_stn), np.int32), np.ones((ring, n_stn, 3)))
        self.step = 0

    @property
    def t_ms(self) -> float:
        return self.step * self.numerics.dt_ms

    @property
    def n_synapses(self) -> int:
        return len(self._wiring.tgt)

    def out_targets(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        """(row pointers, targets) of projection `row` of `params.PROJECTIONS`."""
        w = self._wiring
        n = self.sizes[w.pre[row]]
        ptr = w.ptr[w.start[row]:w.start[row] + n + 1]
        return ptr - ptr[0], w.tgt[ptr[0]:ptr[-1]]

    def stim_count(self, fraction: float) -> int:
        """Stimulated axons at a fraction of the STN: the nearest whole number (ours)."""
        return int(np.floor(fraction * self.sizes[_STN] + 0.5))

    def advance(self, bins: int, pulse: np.ndarray | None = None, fraction: float = 0.0,
                independent_rate_khz: float = 0.0) -> np.ndarray:
        """Simulate `bins` bins. `pulse` marks the steps that carry a pulse to every stimulated axon;
        `independent_rate_khz` instead gives each its own Poisson train. Returns the spikes of each
        population's cell bodies per bin, (bins, 6), in the order of `POPS`."""
        n = bins * self.numerics.steps_per_bin
        pulse = np.zeros(n, np.bool_) if pulse is None else np.asarray(pulse, np.bool_)
        if len(pulse) != n:
            raise ValueError(f"{len(pulse)} pulse flags for {n} steps")
        counts = _advance(self.step, n, self.numerics.dt_ms, self.numerics.steps_per_bin, self.state, self._cells,
                          self._wiring, self._stp, pulse, self.stim_count(fraction), self.rank,
                          independent_rate_khz * self.numerics.dt_ms, self._ext, self._stim)
        self.step += n
        if not np.isfinite(self.state.v).all():
            raise FloatingPointError("a membrane potential is no longer finite")
        return counts


def synapse_response(kind: str, times_ms: np.ndarray, weight: float, tau_ex: float, order: str = "before"
                     ) -> dict[str, np.ndarray]:
    """One plastic synapse driven at `times_ms` (Fig. 5's set-up): F, D and their product as each
    pulse sees them, and the conductance just after each pulse (its local maximum), in nS."""
    stp, k = _stp(NetworkParams(), Numerics(stp_order=order)), STP_TYPES.index(kind)
    F, D, out = np.ones(3), np.ones(3), np.ones(3)
    rows, g, last = [], 0.0, times_ms[0]
    for t in times_ms:
        gap = t - last
        f = 1 + (F[k] - 1) * np.exp(-gap / stp.tF[k])
        d = 1 + (D[k] - 1) * np.exp(-gap / stp.tD[k])
        _spike_stp(F, D, gap, stp, out)
        g = g * np.exp(-gap / tau_ex) + weight * out[k]
        rows.append((t, f, d, out[k], g))
        last = t
    return dict(zip(("t_ms", "F", "D", "FD", "g_peak"), np.array(rows).T))
