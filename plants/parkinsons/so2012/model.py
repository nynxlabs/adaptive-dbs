"""The equations of So, Kent & Grill (2012), Appendix A, and their forward Euler integrator.

`Network` is one seeded copy: `n` STN, GPe, GPi and thalamic cells. Everything advances from the state
at the start of the step, as forward Euler does (§2.1). What we chose ourselves is an argument here;
README.md explains each.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .params import ALPHA, CM, DT_MS, E_SYN, FIRST, G_SYN, GP, I_APP, N_CELLS, POPS, SPIKE_TH_MV, STN, TH, V0_RANGE

KICKS = ("impulse", "euler_step", "while_above")
WIRINGS = ("ring", "symmetric", "random")

# numba freezes module globals, so the constants are compiled in
_S = tuple(float(STN[k]) for k in ("gL", "EL", "gNa", "ENa", "gK", "EK", "gT", "ET", "gCa", "ECa", "gAHP", "EAHP",
                                   "k1", "phi_h", "phi_n", "phi_r", "phi_c", "eps", "kCa"))
_G = tuple(float(GP[k]) for k in ("gL", "EL", "gNa", "ENa", "gK", "EK", "gT", "ET", "gCa", "ECa", "gAHP", "EAHP",
                                  "k1", "phi_h", "phi_n", "phi_r", "tau_r", "eps", "kCa"))
_T = tuple(float(TH[k]) for k in ("gL", "EL", "gNa", "ENa", "gK", "EK", "gT", "ET"))
_Sm, _Sh, _Sn, _Sa, _Sr, _Sc, _Sb = (STN[k] for k in "mhnarcb")
_Gm, _Gh, _Gn, _Ga, _Gr, _Gs = (GP[k] for k in "mhnars")
_Tm, _Th, _Tp, _Tr = (TH[k] for k in "mhpr")
_B0 = float(1.0 / (1.0 + np.exp(4.0)))                      # the constant in Table 2's b_inf
_KICK, _DZ, _DS, _THR = ALPHA["kick"], ALPHA["dz"], ALPHA["ds"], ALPHA["threshold"]
_RISE, _DECAY = FIRST["rise"], FIRST["decay"]
_H1 = (FIRST["theta"] + FIRST["shift"], FIRST["k"])         # H(v - 20) is half open at -37 mV

_GSE, _GSI, _GES, _GEE, _GEI, _GIT = (G_SYN[k] for k in ("stn_gpe", "stn_gpi", "gpe_stn", "gpe_gpe", "gpe_gpi", "gpi_th"))
_ESE, _ESI, _EES, _EEE, _EEI, _EIT = (E_SYN[k] for k in ("stn_gpe", "stn_gpi", "gpe_stn", "gpe_gpe", "gpe_gpi", "gpi_th"))
_TH_SPIKE = float(SPIKE_TH_MV)

_MAGIC = 6755399441055744.0      # 1.5 * 2^52: adding it rounds to a whole number held in the low bits


@njit(inline="always", error_model="numpy")
def _exp(x):
    """exp(x) to about 1e-15 relative, without branches, so a loop over cells compiles to SIMD."""
    x = min(max(x, -700.0), 700.0)
    t = x * 1.4426950408889634 + _MAGIC
    k = t - _MAGIC
    r = (x - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10
    p = 1.0 / 6227020800.0
    for c in (1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0,
              1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0):
        p = p * r + c
    bits = (np.float64(t).view(np.int64) + 1023) << 52
    return p * np.int64(bits).view(np.float64)


@njit(cache=True, error_model="numpy")
def _sig(v, theta, k, out):
    """out = 1 / (1 + exp(-(v - theta) / k)) for every cell."""
    for i in range(v.size):
        out[i] = 1.0 / (1.0 + _exp((theta - v[i]) / k))


@njit(cache=True, error_model="numpy")
def _expo(v, theta, k, out):
    """out = exp((v - theta) / k) for every cell."""
    for i in range(v.size):
        out[i] = _exp((v[i] - theta) / k)


@njit(cache=True, error_model="numpy")
def stn_step(v, g, dt, i_in, w):
    """One Euler step of the STN cells, Table 2. `g` rows: h, n, r, c, CA. `i_in` is every current that
    isn't the cell's own (bias + DBS - synaptic). `w` is scratch."""
    gL, EL, gNa, ENa, gK, EK, gT, ET, gCa, ECa, gA, EA, k1, ph, pn, pr, pc, eps, kCa = _S
    h, n, r, c, ca = g[0], g[1], g[2], g[3], g[4]
    m, hi, ni, a, ri, ci, b, th, tn, tr, tc = w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10]
    _sig(v, _Sm[0], _Sm[1], m)
    _sig(v, _Sh[0], _Sh[1], hi)
    _sig(v, _Sn[0], _Sn[1], ni)
    _sig(v, _Sa[0], _Sa[1], a)
    _sig(v, _Sr[0], _Sr[1], ri)
    _sig(v, _Sc[0], _Sc[1], ci)
    _sig(r, _Sb[0], _Sb[1], b)
    _sig(v, -57.0, -3.0, th)
    _sig(v, -80.0, -26.0, tn)
    _sig(v, -68.0, -2.2, tr)
    _sig(v, -80.0, -26.0, tc)
    for i in range(v.size):
        x = v[i]
        bi = b[i] - _B0
        n2 = n[i] * n[i]
        i_t = gT * a[i] * a[i] * a[i] * bi * bi * r[i] * (x - ET)
        i_ca = gCa * c[i] * c[i] * (x - ECa)
        own = (gL * (x - EL) + gNa * m[i] * m[i] * m[i] * h[i] * (x - ENa) + gK * n2 * n2 * (x - EK)
               + i_t + i_ca + gA * (x - EA) * ca[i] / (ca[i] + k1))
        v[i] = x + dt * (i_in[i] - own) / CM
        h[i] += dt * ph * (hi[i] - h[i]) / (1.0 + 500.0 * th[i])
        n[i] += dt * pn * (ni[i] - n[i]) / (1.0 + 100.0 * tn[i])
        r[i] += dt * pr * (ri[i] - r[i]) / (7.1 + 17.5 * tr[i])
        c[i] += dt * pc * (ci[i] - c[i]) / (1.0 + 10.0 * tc[i])
        ca[i] += dt * eps * (-i_ca - i_t - kCa * ca[i])


@njit(cache=True, error_model="numpy")
def gp_step(v, g, dt, i_in, w):
    """One Euler step of the GPe or GPi cells, Table 3. `g` rows: h, n, r, CA."""
    gL, EL, gNa, ENa, gK, EK, gT, ET, gCa, ECa, gA, EA, k1, ph, pn, pr, tau_r, eps, kCa = _G
    h, n, r, ca = g[0], g[1], g[2], g[3]
    m, hi, ni, a, ri, s, t = w[0], w[1], w[2], w[3], w[4], w[5], w[6]
    _sig(v, _Gm[0], _Gm[1], m)
    _sig(v, _Gh[0], _Gh[1], hi)
    _sig(v, _Gn[0], _Gn[1], ni)
    _sig(v, _Ga[0], _Ga[1], a)
    _sig(v, _Gr[0], _Gr[1], ri)
    _sig(v, _Gs[0], _Gs[1], s)
    _sig(v, -40.0, -12.0, t)
    for i in range(v.size):
        x = v[i]
        n2 = n[i] * n[i]
        tau = 0.05 + 0.27 * t[i]
        i_t = gT * a[i] * a[i] * a[i] * r[i] * (x - ET)
        i_ca = gCa * s[i] * s[i] * s[i] * (x - ECa)
        own = (gL * (x - EL) + gNa * m[i] * m[i] * m[i] * h[i] * (x - ENa) + gK * n2 * n2 * (x - EK)
               + i_t + i_ca + gA * (x - EA) * ca[i] / (ca[i] + k1))
        v[i] = x + dt * (i_in[i] - own) / CM
        h[i] += dt * ph * (hi[i] - h[i]) / tau
        n[i] += dt * pn * (ni[i] - n[i]) / tau
        r[i] += dt * pr * (ri[i] - r[i]) / tau_r
        ca[i] += dt * eps * (-i_ca - i_t - kCa * ca[i])


@njit(cache=True, error_model="numpy")
def th_step(v, g, dt, i_in, w, fourth):
    """One Euler step of the thalamic cells, Table 1. `g` rows: h, r. The bracket of
    I_K = g_K [0.75 (1 - h)] (v - E_K) is to the first power, or to the fourth if `fourth` (our change)."""
    gL, EL, gNa, ENa, gK, EK, gT, ET = _T
    h, r = g[0], g[1]
    m, hi, p, ri, ea, eb, er = w[0], w[1], w[2], w[3], w[4], w[5], w[6]
    _sig(v, _Tm[0], _Tm[1], m)
    _sig(v, _Th[0], _Th[1], hi)
    _sig(v, _Tp[0], _Tp[1], p)
    _sig(v, _Tr[0], _Tr[1], ri)
    _expo(v, -46.0, -18.0, ea)
    _sig(v, -23.0, 5.0, eb)
    _expo(v, -25.0, -10.5, er)
    for i in range(v.size):
        x = v[i]
        k = 0.75 * (1.0 - h[i])
        if fourth:
            k = k * k * k * k
        own = (gL * (x - EL) + gNa * m[i] * m[i] * m[i] * h[i] * (x - ENa) + gK * k * (x - EK)
               + gT * p[i] * p[i] * r[i] * (x - ET))
        v[i] = x + dt * (i_in[i] - own) / CM
        h[i] += dt * (hi[i] - h[i]) * (0.128 * ea[i] + 4.0 * eb[i])
        r[i] += dt * (ri[i] - r[i]) / (0.15 * (28.0 + er[i]))


@njit(cache=True, error_model="numpy")
def _gather(s, pre, out):
    """out[i] = the sum of the presynaptic variable over cell i's inputs (rows of `pre`)."""
    for i in range(out.size):
        a = 0.0
        for j in range(pre.shape[1]):
            a += s[pre[i, j]]
        out[i] = a


@njit(cache=True, error_model="numpy")
def _alpha(v0, v1, s, z, dt, kick):
    """STN and GPi outputs (Table 6). `kick`: 0 impulse, 1 one Euler step of u, 2 u = 1 while above threshold."""
    for i in range(s.size):
        u = 0.0
        if kick == 2:
            u = dt * _KICK if v0[i] > _THR else 0.0
        elif v0[i] < _THR <= v1[i]:
            u = _KICK if kick == 0 else dt * _KICK
        ds = dt * z[i]
        z[i] += u - dt * (_DZ * z[i] + _DS * s[i])
        s[i] += ds


@njit(cache=True, error_model="numpy", nogil=True)
def _run(dt, k0, vs, vg, vi, vt, gs, gg, gi, gt, S, Z, pre, alive, iapp, i_dbs, dbs_on, i_smc, kick, fourth,
         every, syn_mean, spk_t, spk_i):
    """Advance len(i_smc) steps. S rows: stn, gpe, gpi; Z rows: stn, gpi. `alive` is 0 for a lesioned cell,
    whose output stays at zero. Returns the number of spikes."""
    n = vs.size
    w = np.empty((11, n))
    v0 = np.empty((4, n))
    a, b, c, d = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    i_in = np.empty((4, n))
    n_spk = 0
    for k in range(i_smc.size):
        rec = k // every
        acc0 = acc1 = acc2 = 0.0
        for i in range(n):
            v0[0, i], v0[1, i], v0[2, i], v0[3, i] = vs[i], vg[i], vi[i], vt[i]
            acc0 += S[0, i]
            acc1 += S[1, i]
            acc2 += S[2, i]
        syn_mean[0, rec] += acc0 / (n * every)
        syn_mean[1, rec] += acc1 / (n * every)
        syn_mean[2, rec] += acc2 / (n * every)
        _gather(S[1], pre[2], a)                    # GPe -> STN
        for i in range(n):
            i_in[0, i] = iapp[0] + i_dbs[k] * dbs_on[0, i] - _GES * a[i] * (vs[i] - _EES)
        _gather(S[0], pre[0], a)                    # STN -> GPe
        _gather(S[1], pre[3], b)                    # GPe -> GPe
        _gather(S[0], pre[1], c)                    # STN -> GPi
        _gather(S[1], pre[4], d)                    # GPe -> GPi
        for i in range(n):
            i_in[1, i] = iapp[1] + i_dbs[k] * dbs_on[1, i] - _GSE * a[i] * (vg[i] - _ESE) - _GEE * b[i] * (vg[i] - _EEE)
            i_in[2, i] = iapp[2] + i_dbs[k] * dbs_on[2, i] - _GSI * c[i] * (vi[i] - _ESI) - _GEI * d[i] * (vi[i] - _EEI)
            i_in[3, i] = i_smc[k] - _GIT * S[2, i] * (vt[i] - _EIT)      # GPi i -> TH i
        stn_step(vs, gs, dt, i_in[0], w)
        gp_step(vg, gg, dt, i_in[1], w)
        gp_step(vi, gi, dt, i_in[2], w)
        th_step(vt, gt, dt, i_in[3], w, fourth)
        _alpha(v0[0], vs, S[0], Z[0], dt, kick)
        _alpha(v0[2], vi, S[2], Z[1], dt, kick)
        _sig(v0[1], _H1[0], _H1[1], a)
        for i in range(n):
            S[1, i] += dt * (_RISE * (1.0 - S[1, i]) * a[i] - _DECAY * S[1, i])
        for i in range(n):
            S[0, i] *= alive[0, i]
            Z[0, i] *= alive[0, i]
            S[1, i] *= alive[1, i]
            S[2, i] *= alive[2, i]
            Z[1, i] *= alive[2, i]
        t = (k0 + k + 1) * dt
        for i in range(n):
            if v0[0, i] < _THR <= vs[i] and alive[0, i] > 0:
                spk_t[n_spk], spk_i[n_spk] = t, i
                n_spk += 1
            if v0[1, i] < _THR <= vg[i] and alive[1, i] > 0:
                spk_t[n_spk], spk_i[n_spk] = t, n + i
                n_spk += 1
            if v0[2, i] < _THR <= vi[i] and alive[2, i] > 0:
                spk_t[n_spk], spk_i[n_spk] = t, 2 * n + i
                n_spk += 1
            if v0[3, i] < _TH_SPIKE <= vt[i]:
                spk_t[n_spk], spk_i[n_spk] = t, 3 * n + i
                n_spk += 1
    return n_spk


def _inf(v, th, k):
    return 1.0 / (1.0 + np.exp((th - v) / k))


def steady_gates(pop: str, v: np.ndarray) -> np.ndarray:
    """Every gate at its steady state for voltage `v`, calcium at zero (our starting point)."""
    if pop == "th":
        return np.stack([_inf(v, *TH["h"]), _inf(v, *TH["r"])])
    if pop == "stn":
        return np.stack([_inf(v, *STN["h"]), _inf(v, *STN["n"]), _inf(v, *STN["r"]), _inf(v, *STN["c"]), 0 * v])
    return np.stack([_inf(v, *GP["h"]), _inf(v, *GP["n"]), _inf(v, *GP["r"]), 0 * v])


def wiring(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Presynaptic cells, [pathway][post, 2], pathways in the order stn_gpe, stn_gpi, gpe_stn, gpe_gpe, gpe_gpi.

    Every kind gives each cell two inputs and two targets a pathway. "ring": cell j projects
    to cells j and j + 1 (GPe -> GPe: j - 1 and j + 1, so that no cell projects to itself), wrapping
    round. "symmetric": j - 1 and j + 1 everywhere. "random": two random targets, never the cell itself
    for GPe -> GPe. Which neighbours they are is our choice.
    """
    if kind not in WIRINGS:
        raise ValueError(f"wiring is one of {WIRINGS}")
    if n < 3:
        raise ValueError("the wiring needs at least 3 cells per population")
    j = np.arange(n)
    out = []
    for path in ("stn_gpe", "stn_gpi", "gpe_stn", "gpe_gpe", "gpe_gpi"):
        if kind == "random":
            while True:
                a, b = rng.permutation(n), rng.permutation(n)
                if np.all(a != b) and (path != "gpe_gpe" or (np.all(a != j) and np.all(b != j))):
                    break
            out.append(np.stack([a, b], axis=1))
        elif kind == "symmetric" or path == "gpe_gpe":
            out.append(np.stack([(j - 1) % n, (j + 1) % n], axis=1))
        else:
            out.append(np.stack([(j - 1) % n, j], axis=1))
    return np.array(out)


class Network:
    """One seeded network in state "healthy" or "pd".

    `rng` draws the starting voltages (uniform over `V0_RANGE`) and, for random wiring, the connections.
    `lesion` maps a population to the indices of its silenced cells: they give no output and no spikes.
    """

    def __init__(self, state: str = "pd", rng: np.random.Generator | None = None, *, n: int = N_CELLS,
                 dt_ms: float = DT_MS, bias: str | dict = "table5", kick: str = "impulse", wiring_kind: str = "ring",
                 th_k_fourth: bool = False, lesion: dict | None = None, record_ms: float = 1.0):
        rng = rng if rng is not None else np.random.default_rng(0)
        if kick not in KICKS:
            raise ValueError(f"kick is one of {KICKS}")
        table = I_APP[bias] if isinstance(bias, str) else bias
        if state not in table:
            raise ValueError(f"state is one of {sorted(table)}")
        self.n, self.dt, self.state = int(n), float(dt_ms), state
        self.every = round(record_ms / self.dt)
        if self.every < 1 or abs(self.every * self.dt - record_ms) > 1e-9:
            raise ValueError(f"dt_ms must divide {record_ms} ms")
        self.iapp = np.array([table[state][p] for p in POPS[:3]], dtype=float)
        self.kick, self.fourth = KICKS.index(kick), bool(th_k_fourth)
        self.v = {p: rng.uniform(*V0_RANGE, self.n) for p in POPS}
        self.g = {p: steady_gates(p, self.v[p]) for p in POPS}
        self.pre = wiring(wiring_kind, self.n, rng)
        self.S, self.Z = np.zeros((3, self.n)), np.zeros((2, self.n))
        self.alive = np.ones((3, self.n))
        for p, idx in (lesion or {}).items():
            self.alive[POPS.index(p), idx] = 0.0
        self.k = 0

    @property
    def t_ms(self) -> float:
        return self.k * self.dt

    def step(self, i_smc: np.ndarray, i_dbs: np.ndarray | None = None, dbs_on: np.ndarray | None = None) -> dict:
        """Advance len(i_smc) steps (a whole number of ms).

        `i_smc` goes to every thalamic cell, `i_dbs` to the cells marked 1 in `dbs_on` [stn/gpe/gpi, cell];
        both in uA/cm2, one value a step. Returns `syn`, the population mean of S for STN, GPe and GPi
        each ms, and `spikes`, {population: (times ms, cell)}. STN and GP spikes are upward crossings of
        -10 mV, the paper's synaptic threshold; thalamic ones of -40 mV (§2.2).
        """
        m = len(i_smc)
        if m == 0 or m % self.every:
            raise ValueError("step a whole number of recording intervals")
        n = self.n
        i_dbs = np.zeros(m) if i_dbs is None else np.asarray(i_dbs, dtype=float)
        dbs_on = np.zeros((3, n)) if dbs_on is None else np.asarray(dbs_on, dtype=float)
        syn = np.zeros((3, m // self.every))
        cap = int(4 * n * (m * self.dt + 2.0))      # a spike a ms a cell: not reached
        spk_t, spk_i = np.empty(cap), np.empty(cap, dtype=np.int64)
        v, g = self.v, self.g
        c = _run(self.dt, self.k, v["stn"], v["gpe"], v["gpi"], v["th"], g["stn"], g["gpe"], g["gpi"], g["th"],
                 self.S, self.Z, self.pre, self.alive, self.iapp, i_dbs, dbs_on, np.asarray(i_smc, dtype=float),
                 self.kick, self.fourth, self.every, syn, spk_t, spk_i)
        self.k += m
        if not all(np.all(np.isfinite(x)) for x in v.values()):
            raise FloatingPointError("the network diverged (non-finite voltage)")
        t, i = spk_t[:c], spk_i[:c]
        return {"syn": syn, "spikes": {p: (t[i // n == q], i[i // n == q] - q * n) for q, p in enumerate(POPS)}}


@njit(cache=True, error_model="numpy", nogil=True)
def _cells(pop, v, g, dt, current, fourth, trace):
    w = np.empty((11, v.size))
    i_in = np.empty(v.size)
    for k in range(current.shape[1]):
        for i in range(v.size):
            trace[i, k] = v[i]
            i_in[i] = current[i, k]
        if pop == 0:
            stn_step(v, g, dt, i_in, w)
        elif pop == 1:
            gp_step(v, g, dt, i_in, w)
        else:
            th_step(v, g, dt, i_in, w, fourth)


def single_cell(pop: str, current: np.ndarray, *, dt_ms: float = DT_MS, v0: float = -65.0,
                th_k_fourth: bool = False) -> np.ndarray:
    """Voltage of unconnected cells ("stn", "gp" or "th"), one row for each row of `current` (uA/cm2)."""
    current = np.atleast_2d(np.asarray(current, dtype=float))
    v = np.full(current.shape[0], float(v0))
    trace = np.empty_like(current)
    _cells(("stn", "gp", "th").index(pop), v, steady_gates(pop, v), float(dt_ms), current, bool(th_k_fourth), trace)
    return trace
