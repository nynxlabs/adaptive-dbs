"""Compiled integrator (numba): the same model, equations, parameters and forward-Euler
scheme as the NumPy reference path in network.py, step for step:

  1. S of every synaptic column from the kernel states at t_n
  2. Isyn = Gsum * v - GE per cell (the input matrix, stored sparse per network)
  3. forward Euler for every cell (cortex, striatum, STN, GP, TH, in that order)
  4. spike detection (Izhikevich reset; HH upward threshold crossing)
  5. push spikes into the delay buffer, deliver arrivals, propagate kernels exactly to t_{n+1}

Cell constants come from params.py (frozen at compile time). Synapse constants, wiring and
conductances are passed in, so config changes need no recompilation.
The equivalence test (tests/test_fast.py) holds this to the NumPy path; tolerance in README.md.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .params import CM, GP, MSN, STN, STR_GABA, TH

# ------------------------------------------------------------------ constants (params.py)
MSN_GL, MSN_EL, MSN_GNA, MSN_ENA, MSN_GK, MSN_EK, MSN_EM = (MSN[k] for k in ("gl", "El", "gNa", "ENa", "gK", "EK", "Em"))
STR_TAU_I = STR_GABA["tau_i"]
S_GL, S_EL, S_GNA, S_ENA, S_GK, S_EK = (STN[k] for k in ("gl", "El", "gNa", "ENa", "gK", "EK"))
S_GA, S_EA, S_GT, S_GL_CA, S_TAU_D2, S_GCAK, S_ECAK, S_TAU_R = (STN[k] for k in ("ga", "Ea", "gT", "gL", "tau_d2", "gCaK", "ECaK", "tau_r"))
S_ECA_K, S_CA_O, S_CA_IN, S_CA_DECAY = (STN[k] for k in ("eca_k", "ca_o", "ca_in", "ca_decay"))
G_GL, G_EL, G_GNA, G_ENA, G_GK, G_EK = (GP[k] for k in ("gl", "El", "gNa", "ENa", "gK", "EK"))
G_GT, G_ET, G_TAU_R, G_GCA, G_ECA, G_GAHP, G_EAHP, G_K1 = (GP[k] for k in ("gT", "ET", "tau_r", "gCa", "ECa", "gahp", "Eahp", "k1"))
G_PHI_N, G_PHI_H, G_CA_EPS, G_CA_KCA = (GP[k] for k in ("phi_n", "phi_h", "ca_eps", "ca_kca"))
T_GL, T_EL, T_GNA, T_ENA, T_GK, T_EK, T_GT, T_ET = (TH[k] for k in ("gl", "El", "gNa", "ENa", "gK", "EK", "gT", "ET"))


@njit(cache=True, inline="always")
def _sig(x):
    """1 / (1 + exp(-x)), as scipy.special.expit."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@njit(cache=True, inline="always")
def _xexp(x, k):
    """x / (1 - exp(-x/k)) with its limit k at x = 0 (gap.msn_rate_singularities)."""
    if x == 0.0:
        return k
    return x / -math.expm1(-x / k)


@njit(cache=True, parallel=True)
def run_chunk(n_steps, dt, thr, ca_gates_calcium, last_mode,
              ctx_v, ctx_u, ctx_a, ctx_b, ctx_c, ctx_d, v_peak,
              str_v, str_m, str_h, str_n, str_p, str_s, gm,
              stn_v, stn_m, stn_h, stn_n, stn_a, stn_b, stn_p, stn_q, stn_c, stn_d1, stn_d2, stn_r, stn_ca,
              gp_v, gp_h, gp_n, gp_r, gp_ca, gp_iapp,
              th_v, th_h, th_r, th_iapp,
              ax, ay, a_scale, a_decay, a_ratio, a_delay, a_pre,
              bx, by, b_scale, b_decay_x, b_decay_y, b_delay, b_pre,
              row_ptr, cols, mg, mge,
              hist, hist_n,
              i_ctx, i_dbs, spikes, rec_every, v_rec):
    B = ctx_v.shape[0]
    L = hist.shape[0]
    na = ax.shape[1]
    nb = bx.shape[1]
    ncol = na + nb + 20
    n0 = hist_n
    # networks are independent: each runs its own time loop (in parallel), same arithmetic
    for b in prange(B):
        s_all = np.empty(ncol)
        v_all = np.empty(80)
        isyn = np.empty(80)
        n_rec = 0
        for j in range(n_steps):
            hist_n_b = n0 + j + 1
            slot = hist_n_b % L
            # 1. S per column, at t_n
            for c in range(na):
                s_all[c] = a_scale[c] * ax[b, c]
            for c in range(nb):
                s_all[na + c] = b_scale[c] * (bx[b, c] - by[b, c])
            for c in range(20):
                s_all[na + nb + c] = str_s[b, c]
            for i in range(20):
                v_all[i] = ctx_v[b, i]
                v_all[20 + i] = str_v[b, i]
                v_all[50 + i] = gp_v[b, i]
            for i in range(10):
                v_all[40 + i] = stn_v[b, i]
                v_all[70 + i] = th_v[b, i]
            # 2. Isyn = Gsum v - GE
            for i in range(80):
                g = 0.0
                ge = 0.0
                for k in range(row_ptr[b, i], row_ptr[b, i + 1]):
                    g += mg[b, k] * s_all[cols[b, k]]
                    ge += mge[b, k] * s_all[cols[b, k]]
                isyn[i] = g * v_all[i] - ge
            # 3-4. cells
            for i in range(20):  # cortex (cortex.advance)
                v = ctx_v[b, i]
                u = ctx_u[b, i]
                dv = 0.04 * v * v + 5.0 * v + 140.0 - u - isyn[i] + i_ctx[j, b, i]
                du = ctx_a[i] * (ctx_b[i] * v - u)
                v = v + dt * dv
                u = u + dt * du
                if v >= v_peak:
                    spikes[j, b, i] = True
                    ctx_v[b, i] = ctx_c[i]
                    ctx_u[b, i] = u + ctx_d[i]
                else:
                    spikes[j, b, i] = False
                    ctx_v[b, i] = v
                    ctx_u[b, i] = u
            for i in range(20):  # striatum (striatum.advance)
                v = str_v[b, i]
                m = str_m[b, i]
                h = str_h[b, i]
                n = str_n[b, i]
                p = str_p[b, i]
                s = str_s[b, i]
                i_ion = (MSN_GL * (v - MSN_EL) + MSN_GNA * m ** 3 * h * (v - MSN_ENA)
                         + MSN_GK * n ** 4 * (v - MSN_EK) + gm * p * (v - MSN_EM))
                am = 0.32 * _xexp(v + 54.0, 4.0)
                bm = 0.28 * _xexp(-(v + 27.0), 5.0)
                ah = 0.128 * math.exp((-v - 50.0) / 18.0)
                bh = 4.0 / (1.0 + math.exp((-v - 27.0) / 5.0))
                an = 0.032 * _xexp(v + 52.0, 5.0)
                bn = 0.5 * math.exp((-v - 57.0) / 40.0)
                ap = 3.209e-4 * _xexp(v + 30.0, 9.0)
                bp = 3.209e-4 * _xexp(-(v + 30.0), 9.0)
                str_m[b, i] = m + dt * (am * (1.0 - m) - bm * m)
                str_h[b, i] = h + dt * (ah * (1.0 - h) - bh * h)
                str_n[b, i] = n + dt * (an * (1.0 - n) - bn * n)
                str_p[b, i] = p + dt * (ap * (1.0 - p) - bp * p)
                str_s[b, i] = s + dt * (2.0 * (1.0 + math.tanh(v / 4.0)) * (1.0 - s) - s / STR_TAU_I)
                vn = v + dt * (-i_ion - isyn[20 + i]) / CM
                str_v[b, i] = vn
                spikes[j, b, 20 + i] = (v < thr) and (vn >= thr)
            for i in range(10):  # STN (stn.advance)
                v = stn_v[b, i]
                ca = stn_ca[b, i]
                eca = S_ECA_K * math.log(S_CA_O / max(ca, 1e-9))
                m = stn_m[b, i]; h = stn_h[b, i]; n = stn_n[b, i]; a = stn_a[b, i]; bb = stn_b[b, i]
                p = stn_p[b, i]; q = stn_q[b, i]; c = stn_c[b, i]; d1 = stn_d1[b, i]; d2 = stn_d2[b, i]; r = stn_r[b, i]
                i_na = S_GNA * m ** 3 * h * (v - S_ENA)
                i_k = S_GK * n ** 4 * (v - S_EK)
                i_a = S_GA * a ** 2 * bb * (v - S_EA)
                i_L = S_GL_CA * c ** 2 * d1 * d2 * (v - eca)
                i_T = S_GT * p ** 2 * q * (v - eca)
                i_cak = S_GCAK * r ** 2 * (v - S_ECAK)
                i_l = S_GL * (v - S_EL)
                i_ion = i_na + i_k + i_a + i_L + i_T + i_cak + i_l
                if ca_gates_calcium:
                    d2i = _sig(-(ca - 0.1) / 0.02)
                    ri = _sig((ca - 0.17) / 0.08)
                else:
                    d2i = _sig(-(v + 0.1) / 0.02)
                    ri = _sig((v + 0.17) / 0.08)
                stn_m[b, i] = m + dt * (_sig((v + 40.0) / 8.0) - m) / (0.2 + 3.0 * _sig(-(v + 53.0) / 0.7))
                stn_h[b, i] = h + dt * (_sig(-(v + 45.5) / 6.4) - h) / (24.5 / (math.exp((v + 50.0) / 15.0) + math.exp(-(v + 50.0) / 16.0)))
                stn_n[b, i] = n + dt * (_sig((v + 41.0) / 14.0) - n) / (11.0 / (math.exp((v + 40.0) / 40.0) + math.exp(-(v + 40.0) / 50.0)))
                stn_a[b, i] = a + dt * (_sig((v + 45.0) / 14.7) - a) / (1.0 + _sig(-(v + 40.0) / 0.5))
                stn_b[b, i] = bb + dt * (_sig(-(v + 90.0) / 7.5) - bb) / (200.0 / (math.exp((v + 60.0) / 30.0) + math.exp(-(v + 40.0) / 10.0)))
                stn_p[b, i] = p + dt * (_sig((v + 56.0) / 6.7) - p) / (5.0 + 0.33 / (math.exp((v + 27.0) / 10.0) + math.exp(-(v + 102.0) / 15.0)))
                stn_q[b, i] = q + dt * (_sig(-(v + 85.0) / 5.8) - q) / (400.0 / (math.exp((v + 50.0) / 15.0) + math.exp(-(v + 50.0) / 16.0)))
                stn_c[b, i] = c + dt * (_sig((v + 30.6) / 5.0) - c) / (45.0 + 10.0 / (math.exp((v + 27.0) / 20.0) + math.exp(-(v + 50.0) / 15.0)))
                stn_d1[b, i] = d1 + dt * (_sig(-(v + 60.0) / 7.5) - d1) / (400.0 + 500.0 / (math.exp((v + 40.0) / 15.0) + math.exp(-(v + 20.0) / 20.0)))
                stn_d2[b, i] = d2 + dt * (d2i - d2) / S_TAU_D2
                stn_r[b, i] = r + dt * (ri - r) / S_TAU_R
                stn_ca[b, i] = ca + dt * (S_CA_IN * (i_L + i_T) - S_CA_DECAY * ca)
                vn = v + dt * (-i_ion - isyn[40 + i] + i_dbs[j, b, i]) / CM
                stn_v[b, i] = vn
                spikes[j, b, 40 + i] = (v < thr) and (vn >= thr)
            for i in range(20):  # GPe + GPi (pallidum.advance)
                v = gp_v[b, i]
                ca = gp_ca[b, i]
                h = gp_h[b, i]
                n = gp_n[b, i]
                r = gp_r[b, i]
                i_ca = G_GCA * _sig((v + 35.0) / 2.0) ** 2 * (v - G_ECA)
                i_t = G_GT * _sig((v + 57.0) / 2.0) ** 3 * r * (v - G_ET)
                i_ion = (G_GL * (v - G_EL) + G_GK * n ** 4 * (v - G_EK)
                         + G_GNA * _sig((v + 37.0) / 10.0) ** 3 * h * (v - G_ENA)
                         + i_t + i_ca + G_GAHP * (v - G_EAHP) * ca / (ca + G_K1))
                tau_hn = 0.05 + 0.27 * _sig(-(v + 40.0) / 12.0)
                gp_n[b, i] = n + dt * G_PHI_N * (_sig((v + 50.0) / 14.0) - n) / tau_hn
                gp_h[b, i] = h + dt * G_PHI_H * (_sig(-(v + 58.0) / 12.0) - h) / tau_hn
                gp_r[b, i] = r + dt * (_sig(-(v + 70.0) / 2.0) - r) / G_TAU_R
                gp_ca[b, i] = ca + dt * G_CA_EPS * (-i_ca - i_t - G_CA_KCA * ca)
                vn = v + dt * (-i_ion - isyn[50 + i] + gp_iapp[i]) / CM
                gp_v[b, i] = vn
                spikes[j, b, 50 + i] = (v < thr) and (vn >= thr)
            for i in range(10):  # TH (thalamus.advance)
                v = th_v[b, i]
                h = th_h[b, i]
                r = th_r[b, i]
                i_ion = (T_GL * (v - T_EL) + T_GNA * _sig((v + 37.0) / 7.0) ** 3 * h * (v - T_ENA)
                         + T_GK * (0.75 * (1.0 - h)) ** 4 * (v - T_EK)
                         + T_GT * _sig((v + 60.0) / 6.2) ** 2 * r * (v - T_ET))
                tau_h = 1.0 / (0.128 * math.exp(-(v + 46.0) / 18.0) + 4.0 * _sig((v + 23.0) / 5.0))
                th_h[b, i] = h + dt * (_sig(-(v + 41.0) / 4.0) - h) / tau_h
                th_r[b, i] = r + dt * (_sig(-(v + 84.0) / 4.0) - r) / (0.15 * (28.0 + math.exp(-(v + 25.0) / 10.5)))
                vn = v + dt * (-i_ion - isyn[70 + i] + th_iapp) / CM
                th_v[b, i] = vn
                spikes[j, b, 70 + i] = (v < thr) and (vn >= thr)
            # 5. delay buffer, arrivals, exact kernel propagation to t_{n+1}
            for i in range(80):
                hist[slot, b, i] = spikes[j, b, i]
            for c in range(na):
                arr = hist[(hist_n_b - a_delay[c]) % L, b, a_pre[c]]
                x = a_decay[c] * (ax[b, c] + a_ratio[c] * ay[b, c])
                y = a_decay[c] * ay[b, c]
                if arr:
                    if last_mode:
                        y = 1.0
                        x = 0.0
                    else:
                        y += 1.0
                ax[b, c] = x
                ay[b, c] = y
            for c in range(nb):
                arr = hist[(hist_n_b - b_delay[c]) % L, b, b_pre[c]]
                x = b_decay_x[c] * bx[b, c]
                y = b_decay_y[c] * by[b, c]
                if arr:
                    if last_mode:
                        x = 1.0
                        y = 1.0
                    else:
                        x += 1.0
                        y += 1.0
                bx[b, c] = x
                by[b, c] = y
            if rec_every > 0 and hist_n_b % rec_every == 0:
                for i in range(20):
                    v_rec[n_rec, b, i] = ctx_v[b, i]
                    v_rec[n_rec, b, 20 + i] = str_v[b, i]
                    v_rec[n_rec, b, 50 + i] = gp_v[b, i]
                for i in range(10):
                    v_rec[n_rec, b, 40 + i] = stn_v[b, i]
                    v_rec[n_rec, b, 70 + i] = th_v[b, i]
                n_rec += 1
    n_rec_total = 0
    if rec_every > 0:
        for j in range(n_steps):
            if (n0 + j + 1) % rec_every == 0:
                n_rec_total += 1
    return n0 + n_steps, n_rec_total


def sparse_inputs(M: np.ndarray, n_cells: int):
    """CSR of the input matrices per network: (row_ptr, cols, mg, mge), padded to a common nnz."""
    B = M.shape[0]
    mg_full, mge_full = M[:, :n_cells], M[:, n_cells:]
    nz = [np.nonzero((mg_full[b] != 0) | (mge_full[b] != 0)) for b in range(B)]
    nnz = max(len(r) for r, _ in nz)
    row_ptr = np.zeros((B, n_cells + 1), np.int64)
    cols = np.zeros((B, max(nnz, 1)), np.int64)
    mg = np.zeros((B, max(nnz, 1)))
    mge = np.zeros((B, max(nnz, 1)))
    for b, (r, c) in enumerate(nz):  # np.nonzero is row-major, so rows come sorted
        row_ptr[b, 1:] = np.cumsum(np.bincount(r, minlength=n_cells))
        cols[b, :len(c)] = c
        mg[b, :len(c)] = mg_full[b, r, c]
        mge[b, :len(c)] = mge_full[b, r, c]
    return row_ptr, cols, mg, mge
