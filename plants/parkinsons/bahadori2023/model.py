"""The spiking network of Bahadori-Jahromi et al. (2023), Eq. 1-17, compiled with numba.

Written from the paper alone (CC BY 4.0). `Network` steps one copy; the stimulation current comes
in as an array, one value per time step (`controlled.py` makes it).

Integration is ours, since we didn't find the paper's: every membrane current is
g (V - E), so V moves by exponential Euler with the conductances held over the step; gates,
calcium and synapses use forward Euler.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .params import (CM, G_SYN, GP, GP_KIN, I_APP, I_SM, MSN_CURRENTS, MSN_LEAK_NA_K, N, P_CONNECT,
                     PATHWAYS, STN, STN_KIN, SYN_GATE, TH, TH_KIN, Gaps)

SPIKE_MV = 0.0       # ours: a spike is an upward crossing of 0 mV
DT_MS = 0.01         # ours
RECORD_MS = 1.0      # ours: population traces are averaged over 1 ms

_S, _G, _T, _M = (tuple(d.values()) for d in (STN, GP, TH, MSN_LEAK_NA_K))
_SK, _GK, _TK = STN_KIN, GP_KIN, TH_KIN
_SKm, _SKh, _SKn, _SKr, _SKa, _SKs, _SKb = (_SK[k] for k in "mhnrasb")
_GKm, _GKh, _GKn, _GKr, _GKa, _GKs = (_GK[k] for k in "mhnras")
_TKm, _TKh, _TKr, _TKp = (_TK[k] for k in "mhrp")
_KIR, _AF, _AS, _KRP, _NAP, _NAS = (MSN_CURRENTS[k] for k in ("Kir", "Af", "As", "Krp", "NaP", "NaS"))
_KIR_G, _AF_G, _AS_G, _KRP_G, _NAP_G, _NAS_G = (c["g"] for c in (_KIR, _AF, _AS, _KRP, _NAP, _NAS))
_KIR_E, _AF_E, _AS_E, _KRP_E, _NAP_E, _NAS_E = (c["E"] for c in (_KIR, _AF, _AS, _KRP, _NAP, _NAS))
_KIR_M, _AF_M, _AS_M, _KRP_M, _NAP_M, _NAS_M = (c["m"] for c in (_KIR, _AF, _AS, _KRP, _NAP, _NAS))
_AF_H, _AS_H, _KRP_H = _AF["h"], _AS["h"], _KRP["h"]
_HS, _HG, _HM = SYN_GATE["stn"], SYN_GATE["gp"], SYN_GATE["msn"]
_SM = tuple(I_SM.values())


@njit(cache=True, inline="always")
def x_inf(v, theta, sigma):
    """Eq. 4: 1 / (1 + exp(-(V - theta) / sigma))."""
    return 1.0 / (1.0 + math.exp(-(v - theta) / sigma))


@njit(cache=True, inline="always")
def tau_sig(v, k):
    """Eq. 3's time constant from a Table 2 row (ms)."""
    return k[2] + k[3] / (1.0 + math.exp(-(v - k[4]) / k[5]))


@njit(cache=True, inline="always")
def tau_bell(v, k):
    """Eq. 14 from a Table 4 row (ms)."""
    x = (v - k[3]) / k[4]
    return k[2] / (math.exp(-x) + math.exp(x))


@njit(cache=True, inline="always")
def tau_h_as(v):
    """Inactivation of the slow A current, §2.2.4 (ms)."""
    x = (v + 38.2) / 28.0
    return 1790.0 + 2930.0 * math.exp(-x * x) * x


@njit(cache=True, inline="always")
def _rate(x):
    """0.1 x / (1 - exp(-0.1 x)): the form of alpha_m and 10 alpha_n (Eq. 12), 1 at x = 0."""
    y = 0.1 * x
    return 1.0 + 0.5 * y if abs(y) < 1e-6 else y / -math.expm1(-y)


@njit(cache=True, inline="always")
def b_inf(r):
    """Eq. 4, second line."""
    th, s = _SKb
    return 1.0 / (1.0 + math.exp((r - th) / s)) - 1.0 / (1.0 + math.exp(-th / s))


@njit(cache=True, inline="always")
def h_syn(v, k):
    """Eq. 16's H_inf(V - theta), with both shifts (Table 5)."""
    return 1.0 / (1.0 + math.exp(-(v - k[2] - k[0]) / k[1]))


@njit(cache=True, inline="always")
def i_sm(t):
    """Eq. 17, read as the rectangular pulse the text describes: `width` ms once a period (pA/um^2)."""
    amp, period, width = _SM
    a = math.sin(2.0 * math.pi * t / period) > 0.0
    b = math.sin(2.0 * math.pi * (t + width) / period) > 0.0
    return amp if a and not b else 0.0


@njit(cache=True)
def msn_step(v, g, dt, drive):
    """One MSN for one step; `g` holds h, n, m_Af, h_Af, m_As, h_As, m_Krp, m_NaP, m_NaS."""
    gL, gK, gNa, EL, EK, ENa, phi = _M
    am = _rate(v + 35.0)
    m = am / (am + 4.0 * math.exp(-(v + 60.0) / 18.0))
    h_krp = x_inf(v, _KRP_H[0], _KRP_H[1])   # we found no time constant: instantaneous
    c_na = gNa * m * m * m * g[0]
    c_k = gK * g[1] ** 4
    c_kir = _KIR_G * x_inf(v, _KIR_M[0], _KIR_M[1])
    c_af, c_as = _AF_G * g[2] * g[3], _AS_G * g[4] * g[5]
    c_krp, c_nap, c_nas = _KRP_G * g[6] * h_krp, _NAP_G * g[7], _NAS_G * g[8]
    G = gL + c_na + c_k + c_kir + c_af + c_as + c_krp + c_nap + c_nas
    I = (gL * EL + c_na * ENa + c_k * EK + c_kir * _KIR_E + c_af * _AF_E + c_as * _AS_E
         + c_krp * _KRP_E + c_nap * _NAP_E + c_nas * _NAS_E + drive)
    g[0] += dt * phi * (0.07 * math.exp(-(v + 58.0) / 20.0) * (1.0 - g[0])
                        - g[0] / (math.exp(-0.1 * (v + 28.0)) + 1.0))
    g[1] += dt * phi * (0.1 * _rate(v + 34.0) * (1.0 - g[1]) - 0.125 * math.exp(-(v + 44.0) / 80.0) * g[1])
    g[2] += dt * (x_inf(v, _AF_M[0], _AF_M[1]) - g[2]) / _AF_M[2]
    g[3] += dt * (x_inf(v, _AF_H[0], _AF_H[1]) - g[3]) / _AF_H[2]
    g[4] += dt * (x_inf(v, _AS_M[0], _AS_M[1]) - g[4]) / tau_bell(v, _AS_M)
    g[5] += dt * (x_inf(v, _AS_H[0], _AS_H[1]) - g[5]) / tau_h_as(v)
    g[6] += dt * (x_inf(v, _KRP_M[0], _KRP_M[1]) - g[6]) / tau_bell(v, _KRP_M)
    g[7] += dt * (x_inf(v, _NAP_M[0], _NAP_M[1]) - g[7]) / _NAP_M[2]
    g[8] += dt * (x_inf(v, _NAS_M[0], _NAS_M[1]) - g[8]) / tau_bell(v, _NAS_M)
    return I / G + (v - I / G) * math.exp(-dt * G / CM)


@njit(cache=True)
def stn_step(v, g, dt, g_syn, i_syn, drive):
    """One STN cell; `g` holds h, n, r, [Ca]. g_syn, i_syn: summed synaptic g and g E."""
    gL, gK, gNa, gT, gCa, gAHP, eps, kCa, k1, EL, EK, ENa, ECa = _S
    m = x_inf(v, _SKm[0], _SKm[1])
    a = x_inf(v, _SKa[0], _SKa[1])
    s = x_inf(v, _SKs[0], _SKs[1])
    b = b_inf(g[2])
    c_na = gNa * m * m * m * g[0]
    c_k = gK * g[1] ** 4
    c_t, c_ca = gT * a * a * a * b * b, gCa * s * s
    c_ahp = gAHP * g[3] / (g[3] + k1)
    G = gL + c_na + c_k + c_t + c_ca + c_ahp + g_syn
    I = gL * EL + c_na * ENa + (c_k + c_ahp) * EK + (c_t + c_ca) * ECa + i_syn + drive
    for j, k in enumerate((_SKh, _SKn, _SKr)):
        g[j] += dt * k[6] * (x_inf(v, k[0], k[1]) - g[j]) / tau_sig(v, k)
    g[3] += dt * eps * (-(c_t + c_ca) * (v - ECa) - kCa * g[3])
    return I / G + (v - I / G) * math.exp(-dt * G / CM)


@njit(cache=True)
def gp_step(v, g, dt, g_syn, i_syn, drive):
    """One GPe or GPi cell; `g` holds h, n, r, [Ca]."""
    gL, gK, gNa, gT, gCa, gAHP, eps, kCa, k1, EL, EK, ENa, ECa = _G
    m = x_inf(v, _GKm[0], _GKm[1])
    a = x_inf(v, _GKa[0], _GKa[1])
    s = x_inf(v, _GKs[0], _GKs[1])
    c_na = gNa * m * m * m * g[0]
    c_k = gK * g[1] ** 4
    c_t, c_ca = gT * a * a * a * g[2], gCa * s * s
    c_ahp = gAHP * g[3] / (g[3] + k1)
    G = gL + c_na + c_k + c_t + c_ca + c_ahp + g_syn
    I = gL * EL + c_na * ENa + (c_k + c_ahp) * EK + (c_t + c_ca) * ECa + i_syn + drive
    for j, k in enumerate((_GKh, _GKn, _GKr)):
        g[j] += dt * k[6] * (x_inf(v, k[0], k[1]) - g[j]) / tau_sig(v, k)
    g[3] += dt * eps * (-(c_t + c_ca) * (v - ECa) - kCa * g[3])
    return I / G + (v - I / G) * math.exp(-dt * G / CM)


@njit(cache=True)
def th_step(v, g, dt, g_syn, i_syn, drive, sign):
    """One thalamic cell; `g` holds h, r. `sign` is -1 (h, r fall with voltage) or +1."""
    gL, gK, gNa, gT, EL, EK, ENa, ET = _T
    m = x_inf(v, _TKm[0], _TKm[1])
    p = x_inf(v, _TKp[0], _TKp[1])
    c_na = gNa * m * m * m * g[0]
    c_k = gK * (0.75 * (1.0 - g[0])) ** 4
    c_t = gT * p * p * g[1]
    G = gL + c_na + c_k + c_t + g_syn
    I = gL * EL + c_na * ENa + c_k * EK + c_t * ET + i_syn + drive
    rate_h = 0.128 * math.exp(-(v + 46.0) / 18.0) + 4.0 / (1.0 + math.exp(-(v + 23.0) / 5.0))
    g[0] += dt * (x_inf(v, _TKh[0], sign * _TKh[1]) - g[0]) * rate_h
    g[1] += dt * (x_inf(v, _TKr[0], sign * _TKr[1]) - g[1]) / (0.4 * (28.0 + math.exp(-(v + 25.0) / 10.5)))
    return I / G + (v - I / G) * math.exp(-dt * G / CM)


@njit(cache=True)
def _drive_sum(W, s, out):
    for i in range(W.shape[0]):
        a = 0.0
        for j in range(W.shape[1]):
            a += W[i, j] * s[j]
        out[i] = a


@njit(cache=True, nogil=True)
def _run(n_steps, k0, dt, every, off, v, s, msn, stn, gp, th, W_sge, W_sgi, W_ges, W_gegi, W_gege,
         W_d1gi, W_d2ge, W_gith, ab, e_exc, e_inh, i_ctx, iapp, sign, i_dbs, lfp, spk_t, spk_i, n_spk):
    """Advance `n_steps`. Cells sit in one array, ordered d1, d2, stn, gpe, gpi, th at `off`."""
    o_d2, o_stn, o_gpe, o_gpi, o_th, n_all = off[1], off[2], off[3], off[4], off[5], off[6]
    n_stn, n_gpe, n_gpi, n_th = o_gpe - o_stn, o_gpi - o_gpe, o_th - o_gpi, n_all - o_th
    sge, dge, gge = np.empty(n_gpe), np.empty(n_gpe), np.empty(n_gpe)
    sgi, ggi, dgi = np.empty(n_gpi), np.empty(n_gpi), np.empty(n_gpi)
    gs, gt = np.empty(n_stn), np.empty(n_th)
    for k in range(n_steps):
        t = (k0 + k) * dt
        s_d1, s_d2, s_stn = s[:o_d2], s[o_d2:o_stn], s[o_stn:o_gpe]
        s_gpe, s_gpi = s[o_gpe:o_gpi], s[o_gpi:o_th]
        _drive_sum(W_sge, s_stn, sge); _drive_sum(W_gege, s_gpe, gge); _drive_sum(W_d2ge, s_d2, dge)
        _drive_sum(W_sgi, s_stn, sgi); _drive_sum(W_gegi, s_gpe, ggi); _drive_sum(W_d1gi, s_d1, dgi)
        _drive_sum(W_ges, s_gpe, gs); _drive_sum(W_gith, s_gpi, gt)
        ism = i_sm(t)
        rec = (k0 + k) // every - k0 // every
        for q, (a, b) in enumerate(((o_stn, o_gpe), (o_gpe, o_gpi), (o_gpi, o_th))):
            acc = 0.0
            for i in range(a, b):
                acc += s[i]
            lfp[q, rec] += acc / ((b - a) * every)
        for i in range(n_all):
            v0 = v[i]
            if i < o_stn:
                v1 = msn_step(v0, msn[i], dt, i_ctx)
                kin, A, B = _HM, ab[4], ab[5]
            elif i < o_gpe:
                j = i - o_stn
                v1 = stn_step(v0, stn[j], dt, gs[j], gs[j] * e_inh, iapp[0] + ism + i_dbs[k])
                kin, A, B = _HS, ab[0], ab[1]
            elif i < o_gpi:
                j = i - o_gpe
                inh = gge[j] + dge[j]
                v1 = gp_step(v0, gp[j], dt, sge[j] + inh, sge[j] * e_exc + inh * e_inh, iapp[1])
                kin, A, B = _HG, ab[2], ab[3]
            elif i < o_th:
                j = i - o_gpi
                inh = ggi[j] + dgi[j]
                v1 = gp_step(v0, gp[n_gpe + j], dt, sgi[j] + inh, sgi[j] * e_exc + inh * e_inh, iapp[2])
                kin, A, B = _HG, ab[2], ab[3]
            else:
                j = i - o_th
                v1 = th_step(v0, th[j], dt, gt[j], gt[j] * e_inh, ism, sign)
                kin, A, B = _HG, 0.0, 0.0
            if A > 0.0:
                s[i] += dt * (A * (1.0 - s[i]) * h_syn(v0, kin) - B * s[i])
            v[i] = v1
            if v0 < SPIKE_MV <= v1 and n_spk < spk_t.size:
                spk_t[n_spk], spk_i[n_spk] = t + dt, i
                n_spk += 1
    return n_spk


class Network:
    """One seeded copy of the network in state "normal" or "pd".

    The seed draws the wiring (each pair connected with its Table 1 probability, independently, no
    GPe self-connections) and the starting voltages (uniform, -70 to -50 mV; gates at their steady
    state, calcium and synapses at 0). Both are our choices.
    """

    def __init__(self, gaps: Gaps, state: str, seed: int, *, dt_ms: float = DT_MS,
                 th_inactivation: bool = True):
        if state not in G_SYN:
            raise ValueError(f"state is one of {sorted(G_SYN)}")
        self.gaps, self.state, self.dt = gaps, state, float(dt_ms)
        self.every = round(RECORD_MS / self.dt)
        if self.every < 1 or abs(self.every * self.dt - RECORD_MS) > 1e-9:
            raise ValueError(f"dt_ms must divide {RECORD_MS} ms")
        self.sign = -1.0 if th_inactivation else 1.0
        rng = np.random.default_rng(seed)
        self.offsets = np.cumsum([0, *N.values()])
        # weights [post, pre], nS/um^2
        self.W = {}
        for p in PATHWAYS:
            pre, post = p.split("_")
            mask = rng.random((N[post], N[pre])) < P_CONNECT[p]
            if pre == post:
                np.fill_diagonal(mask, False)
            self.W[p] = mask * G_SYN[state][p]
        self.v = rng.uniform(-70.0, -50.0, self.offsets[-1])
        self.s = np.zeros(self.offsets[-1])
        o = dict(zip(N, self.offsets))
        vm, vs = self.v[:o["stn"]], self.v[o["stn"]:o["gpe"]]
        vg, vt = self.v[o["gpe"]:o["th"]], self.v[o["th"]:]
        inf = lambda v, k, sg=1.0: 1.0 / (1.0 + np.exp(-(v - k[0]) / (sg * k[1])))  # noqa: E731
        self.msn = np.stack([_msn_h0(vm), _msn_n0(vm)] + [inf(vm, k) for k in (
            _AF_M, _AF_H, _AS_M, _AS_H, _KRP_M, _NAP_M, _NAS_M)], axis=1)
        self.stn = np.stack([inf(vs, _SKh), inf(vs, _SKn), inf(vs, _SKr), 0 * vs], axis=1)
        self.gp = np.stack([inf(vg, _GKh), inf(vg, _GKn), inf(vg, _GKr), 0 * vg], axis=1)
        self.th = np.stack([inf(vt, _TKh, self.sign), inf(vt, _TKr, self.sign)], axis=1)
        self.k = 0  # steps taken

    @property
    def t_ms(self) -> float:
        return self.k * self.dt

    def step(self, i_dbs: np.ndarray) -> dict:
        """Advance len(i_dbs) steps under that STN current (pA/um^2), a whole number of ms.

        Returns `lfp` (stn, gpe, gpi rows; the population mean of s, one column a ms) and `spikes`,
        {population: (times ms, cell index)}.
        """
        n = len(i_dbs)
        if n % self.every:
            raise ValueError(f"step a whole number of {RECORD_MS} ms")
        g = self.gaps
        lfp = np.zeros((3, n // self.every))
        cap = int(self.offsets[-1] * (n * self.dt + 1.0))   # one spike a ms a cell: never reached
        spk_t, spk_i = np.empty(cap), np.empty(cap, dtype=np.int64)
        ab = np.array([g.a_stn, g.b_stn, g.a_gp, g.b_gp, g.a_msn, g.b_msn])
        iapp = np.array([I_APP[self.state][p] for p in ("stn", "gpe", "gpi")])
        c = _run(n, self.k, self.dt, self.every, self.offsets, self.v, self.s, self.msn, self.stn, self.gp,
                 self.th, *(self.W[p] for p in ("stn_gpe", "stn_gpi", "gpe_stn", "gpe_gpi", "gpe_gpe",
                                                "d1_gpi", "d2_gpe", "gpi_th")),
                 ab, g.e_exc, g.e_inh, g.i_ctx, iapp, self.sign, np.asarray(i_dbs, dtype=float),
                 lfp, spk_t, spk_i, 0)
        if not np.all(np.isfinite(self.v)):
            raise FloatingPointError("the network diverged (non-finite voltage)")
        self.k += n
        t, i = spk_t[:c], spk_i[:c]
        spikes = {}
        for p, lo, hi in zip(N, self.offsets[:-1], self.offsets[1:]):
            m = (i >= lo) & (i < hi)
            spikes[p] = (t[m], i[m] - lo)
        return {"lfp": lfp, "spikes": spikes}


def _msn_h0(v):
    a = 0.07 * np.exp(-(v + 58) / 20)
    return a / (a + 1 / (np.exp(-0.1 * (v + 28)) + 1))


def _msn_n0(v):
    a = 0.1 * np.array([_rate(x + 34) for x in v])
    return a / (a + 0.125 * np.exp(-(v + 44) / 80))
