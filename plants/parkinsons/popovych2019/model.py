"""The network of Popovych & Tass 2019, Eq. (1)-(4) and (6), stepped with fixed-step RK4.

Per cell: Cm v' = -IL - IK - INa - IT - ICa - IAHP - Isyn + Iapp + Istim, [Ca]' = eps (-ICa - IT -
kCa [Ca]), X' = phi_X (X_inf(v) - X) / tau_X(v) for X = n, h, r, and the synaptic variable s' =
alpha H_inf(v - theta_g) (1 - s) - beta s. The LFP is the mean s of the STN cells, and the filter
u'' + a_d u' + w^2 u = k_f LFP is integrated with the cells (output x = u').

State layout: `y[row, cell]`, rows V, N, H, R, CA, S for the STN, the same six for the GPe
(+ 6); `f = [u, x]`. `rhs_reference` is the plain NumPy version of the right-hand side that the
tests hold the compiled one (`_rhs`) to.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .params import CellParams, NetworkParams, Numerics, PulseShape

V, N, H, R, CA, S = range(6)
ROWS = 12

# Rows of the sigmoid table: every sigmoid of Eq. (1)-(4), one column per cell, so they're all
# evaluated in one loop over a flat array (which the compiler can vectorize).
_M, _HI, _NI, _RI, _A, _SI, _TH, _TN, _TR, _HG, _B = range(11)
_NSIG = 11


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


# ---------------------------------------------------------------- NumPy reference


def cell_rhs_reference(c: CellParams, y: np.ndarray, isyn, iapp, eps, istim) -> np.ndarray:
    """d/dt of one population's six rows (Eq. 1-4), written as the paper prints them."""
    v, n, h, r, ca, s = y
    m_inf, h_inf, n_inf, r_inf, a_inf, s_inf = (
        _sigmoid((v - getattr(c, f"theta_{X}")) / getattr(c, f"sigma_{X}")) for X in "mhnras")
    tau_h = c.tau_h0 + c.tau_h1 * _sigmoid((v - c.theta_h_tau) / c.sigma_h_tau)
    tau_n = c.tau_n0 + c.tau_n1 * _sigmoid((v - c.theta_n_tau) / c.sigma_n_tau)
    IL = c.gL * (v - c.vL)
    IK = c.gK * n**4 * (v - c.vK)
    INa = c.gNa * m_inf**3 * h * (v - c.vNa)
    ICa = c.gCa * s_inf**2 * (v - c.vCa)
    IAHP = c.gAHP * (v - c.vK) * (ca / (ca + c.k1))
    if c.theta_b is not None:       # STN
        b_inf = 1 / (1 + np.exp((r - c.theta_b) / c.sigma_b)) - 1 / (1 + np.exp(-c.theta_b / c.sigma_b))
        IT = c.gT * a_inf**3 * b_inf**2 * (v - c.vCa)
        tau_r = c.tau_r0 + c.tau_r1 * _sigmoid((v - c.theta_r_tau) / c.sigma_r_tau)
    else:                           # GPe
        IT = c.gT * a_inf**3 * r * (v - c.vCa)
        tau_r = c.tau_r
    return np.array([
        (-IL - IK - INa - IT - ICa - IAHP - isyn + iapp + istim) / c.Cm,
        c.phi_n * (n_inf - n) / tau_n,
        c.phi_h * (h_inf - h) / tau_h,
        c.phi_r * (r_inf - r) / tau_r,
        eps * (-ICa - IT - c.kCa * ca),
        c.alpha * _sigmoid((v - c.theta_g - c.theta_gH) / c.sigma_gH) * (1 - s) - c.beta * s,
    ])


def rhs_reference(p: NetworkParams, y, f, iapp_stn, eps_gpe, istim):
    """Right-hand side of the whole network and the LFP filter, in plain NumPy."""
    stn, gpe = y[:6], y[6:]
    n = p.n
    sum_g = sum(gpe[S][(np.arange(n) + o) % n] for o in p.stn_from_gpe)
    sum_s = sum(stn[S][(np.arange(n) + o) % n] for o in p.gpe_from_stn)
    dy = np.concatenate([
        cell_rhs_reference(p.stn, stn, p.g_gs * (stn[V] - p.v_gs) * sum_g, iapp_stn, p.stn.eps_mean, istim),
        cell_rhs_reference(p.gpe, gpe, p.g_sg * (gpe[V] - p.v_sg) * sum_s, p.gpe.Iapp_mean, eps_gpe, 0.0),
    ])
    w = 2 * math.pi / p.filter_period_ms
    df = np.array([f[1], p.filter_kf * stn[S].mean() - p.filter_alpha * f[1] - w * w * f[0]])
    return dy * p.time_scale, df


# ---------------------------------------------------------------- compiled


def _sig_table(c: CellParams) -> np.ndarray:
    """(offset, slope) of each sigmoid 1 / (1 + exp(-(x - offset) slope)), x = v (or r for _B)."""
    t = np.zeros((_NSIG, 2))
    for k, X in ((_M, "m"), (_HI, "h"), (_NI, "n"), (_RI, "r"), (_A, "a"), (_SI, "s")):
        t[k] = getattr(c, f"theta_{X}"), 1 / getattr(c, f"sigma_{X}")
    t[_TH] = c.theta_h_tau, 1 / c.sigma_h_tau
    t[_TN] = c.theta_n_tau, 1 / c.sigma_n_tau
    t[_HG] = c.theta_g + c.theta_gH, 1 / c.sigma_gH
    if c.theta_b is not None:
        t[_TR] = c.theta_r_tau, 1 / c.sigma_r_tau
        t[_B] = c.theta_b, -1 / c.sigma_b        # b_inf's exponent has no minus sign
    return t


def _const_table(c: CellParams) -> np.ndarray:
    b0 = 0.0 if c.theta_b is None else 1 / (1 + math.exp(-c.theta_b / c.sigma_b))
    tau_r0 = c.tau_r if c.tau_r is not None else c.tau_r0
    return np.array([c.gL, c.gK, c.gNa, c.gT, c.gCa, c.gAHP, c.vL, c.vK, c.vNa, c.vCa,
                     c.tau_h0, c.tau_h1, c.tau_n0, c.tau_n1, tau_r0, c.tau_r1 or 0.0,
                     c.phi_h, c.phi_n, c.phi_r, c.k1, c.kCa, c.alpha, c.beta, 1 / c.Cm, b0])


_FM = {"contract", "nsz", "arcp"}    # fused multiply-add and the like; no reordering of sums


@njit(cache=True, error_model="numpy", fastmath=_FM)
def _sigmoids(x):
    """x <- 1 / (1 + exp(-x)) in place, for a flat array.

    exp by its Taylor polynomial at -x/1024 (|x| <= 40, so the argument is under 0.04 and the
    remainder under 1e-15) squared ten times: branch-free, so it vectorizes. Beyond |x| = 40 the
    sigmoid is within 5e-18 of 0 or 1. A test holds it to 1e-12 of np.exp.
    """
    for i in range(x.size):
        z = -min(max(x[i], -40.0), 40.0) * (1.0 / 1024.0)
        e = 1.0 + z * (1.0 + z * (1 / 2 + z * (1 / 6 + z * (1 / 24 + z * (1 / 120 + z * (1 / 720 + z * (1 / 5040)))))))
        e *= e; e *= e; e *= e; e *= e; e *= e  # noqa: E702
        e *= e; e *= e; e *= e; e *= e; e *= e  # noqa: E702
        x[i] = 1.0 / (1.0 + e)


@njit(cache=True, error_model="numpy", fastmath=_FM)
def _cells(y, dy, base, c, sig, g, tab, is_stn, isyn_g, isyn_v, syn, iapp, eps, istim_a, istim_w, scale):
    """One population's right-hand side. `base`: its first row in y; `syn`: summed inputs."""
    n = y.shape[1]
    v = y[base]
    for k in range(_NSIG - 1):
        if k == _TR and not is_stn:
            for j in range(n):
                g[k, j] = 0.0
            continue
        o, sl = tab[k, 0], tab[k, 1]
        row = g[k]
        for j in range(n):
            row[j] = (v[j] - o) * sl
    r = y[base + R]
    row = g[_B]
    o, sl = tab[_B, 0], tab[_B, 1]
    for j in range(n):
        row[j] = (r[j] - o) * sl
    _sigmoids(sig)
    (gL, gK, gNa, gT, gCa, gAHP, vL, vK, vNa, vCa, th0, th1, tn0, tn1, tr0, tr1,
     ph, pn, pr, k1, kCa, al, be, iCm, b0) = c
    for j in range(n):
        vj, nj, hj, rj = v[j], y[base + N, j], y[base + H, j], y[base + R, j]
        ca, s = y[base + CA, j], y[base + S, j]
        m, a, si = g[_M, j], g[_A, j], g[_SI, j]
        if is_stn:
            b = g[_B, j] - b0
            t_gate = b * b
        else:
            t_gate = rj
        it = gT * a * a * a * t_gate * (vj - vCa)
        ica = gCa * si * si * (vj - vCa)
        n2 = nj * nj
        cur = (gL * (vj - vL) + gK * n2 * n2 * (vj - vK) + gNa * m * m * m * hj * (vj - vNa)
               + it + ica + gAHP * (vj - vK) * ca / (ca + k1) + isyn_g * (vj - isyn_v) * syn[j])
        dy[base + V, j] = scale * iCm * (iapp[j] + istim_a[j] * istim_w - cur)
        dy[base + N, j] = scale * pn * (g[_NI, j] - nj) / (tn0 + tn1 * g[_TN, j])
        dy[base + H, j] = scale * ph * (g[_HI, j] - hj) / (th0 + th1 * g[_TH, j])
        dy[base + R, j] = scale * pr * (g[_RI, j] - rj) / (tr0 + tr1 * g[_TR, j])
        dy[base + CA, j] = scale * eps[j] * (-ica - it - kCa * ca)
        dy[base + S, j] = scale * (al * g[_HG, j] * (1.0 - s) - be * s)


@njit(cache=True, error_model="numpy", fastmath=_FM)
def _rhs(y, f, dy, df, w, wave, amp, P):
    """Right-hand side of everything. `w`: work arrays, `P`: the constant tables."""
    sig, g, syn, zero = w
    cs, cg, ts, tg, net, off_s, off_g, iapp_s, iapp_g, eps_s, eps_g = P
    g_sg, g_gs, v_sg, v_gs, a_d, kf, w2, scale = net
    n = y.shape[1]
    lfp = 0.0
    for j in range(n):
        lfp += y[S, j]
    lfp /= n
    for j in range(n):
        t = 0.0
        for o in off_s:
            t += y[6 + S, (j + o) % n]
        syn[j] = t
    _cells(y, dy, 0, cs, sig, g, ts, True, g_gs, v_gs, syn, iapp_s, eps_s, amp, wave, scale)
    for j in range(n):
        t = 0.0
        for o in off_g:
            t += y[S, (j + o) % n]
        syn[j] = t
    _cells(y, dy, 6, cg, sig, g, tg, False, g_sg, v_sg, syn, iapp_g, eps_g, zero, 0.0, scale)
    df[0] = f[1]
    df[1] = kf * lfp - a_d * f[1] - w2 * f[0]
    return lfp


@njit(cache=True, error_model="numpy", fastmath=_FM)
def _advance(y, f, dt, waves, amp, P, thr, every, k0, lfp_out, x_out, sp_step, sp_cell):
    """len(waves) RK4 steps in place. waves[i] is constant over step i (pulse edges are on the
    grid); cell j gets amp[j] * waves[i]. Returns the number of spikes (STN 0..n-1, GPe n..)."""
    n = y.shape[1]
    sig = np.zeros(_NSIG * n)
    w = (sig, sig.reshape(_NSIG, n), np.zeros(n), np.zeros(n))
    k = [np.zeros_like(y) for _ in range(4)]
    kf = [np.zeros(2) for _ in range(4)]
    yt, ft = np.empty_like(y), np.empty(2)
    flat, tflat = y.ravel(), yt.ravel()
    nsp = nout = 0
    vs, vg = np.empty(n), np.empty(n)
    for i in range(waves.size):
        vs[:] = y[V]
        vg[:] = y[6 + V]
        for st in range(4):
            if st == 0:
                _rhs(y, f, k[0], kf[0], w, waves[i], amp, P)
                continue
            h = dt if st == 3 else 0.5 * dt
            kp = k[st - 1].ravel()
            for q in range(flat.size):
                tflat[q] = flat[q] + h * kp[q]
            ft[0] = f[0] + h * kf[st - 1][0]
            ft[1] = f[1] + h * kf[st - 1][1]
            _rhs(yt, ft, k[st], kf[st], w, waves[i], amp, P)
        k1, k2, k3, k4 = k[0].ravel(), k[1].ravel(), k[2].ravel(), k[3].ravel()
        for q in range(flat.size):
            flat[q] += dt / 6.0 * (k1[q] + 2.0 * k2[q] + 2.0 * k3[q] + k4[q])
        for q in range(2):
            f[q] += dt / 6.0 * (kf[0][q] + 2.0 * kf[1][q] + 2.0 * kf[2][q] + kf[3][q])
        for j in range(n):
            if vs[j] < thr <= y[V, j]:
                if nsp < sp_step.size:
                    sp_step[nsp], sp_cell[nsp] = k0 + i + 1, j
                nsp += 1
        for j in range(n):
            if vg[j] < thr <= y[6 + V, j]:
                if nsp < sp_step.size:
                    sp_step[nsp], sp_cell[nsp] = k0 + i + 1, n + j
                nsp += 1
        if (k0 + i + 1) % every == 0:
            t = 0.0
            for j in range(n):
                t += y[S, j]
            lfp_out[nout], x_out[nout] = t / n, f[1]
            nout += 1
    return nsp


# ---------------------------------------------------------------- network


def whole(x: float, what: str) -> int:
    k = round(x)
    if abs(x - k) > 1e-6:
        raise ValueError(f"{what} is {x:.4f} integration steps, not a whole number: change steps_per_ms")
    return int(k)


def pulse_wave(shape: PulseShape, num: Numerics) -> np.ndarray:
    """Eq. (7) without A(t_n), one value per integration step over one pulse period."""
    m = num.steps_per_ms
    period = whole(1000.0 * m / shape.frequency_hz, "the pulse period")
    pw, gap = whole(shape.pw_ms * m, "the pulse width"), whole(shape.gap_ms * m, "the interphase gap")
    if pw < 1 or gap < 0 or pw > period:
        raise ValueError("the pulse doesn't fit its period")
    w = np.zeros(period)
    w[:pw] = -shape.ratio
    w[pw + gap:pw + gap + shape.ratio * pw] = 1.0      # slicing cuts it at the next pulse
    return w


class Network:
    """The two populations and the LFP filter. `advance(waves, amp)` takes one waveform value per
    step and one factor per STN cell, so any stimulus shape and any spatial profile fit."""

    def __init__(self, params: NetworkParams | None = None, numerics: Numerics | None = None, seed: int = 0):
        self.p, self.num = p, num = params or NetworkParams(), numerics or Numerics()
        # Three separate streams, so a change in one draw leaves the others alone.
        r_i, r_e, r_v = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
        self.iapp_stn = p.stn.Iapp_mean + p.stn.Iapp_sd * r_i.standard_normal(p.n)
        self.eps_gpe = p.gpe.eps_mean + p.gpe.eps_sd * r_e.standard_normal(p.n)
        self.y = np.zeros((ROWS, p.n))
        for base, c in ((0, p.stn), (6, p.gpe)):
            v = r_v.uniform(*num.v0_range, p.n)
            self.y[base + V] = v
            for row, X in ((N, "n"), (H, "h"), (R, "r")):
                self.y[base + row] = _sigmoid((v - getattr(c, f"theta_{X}")) / getattr(c, f"sigma_{X}"))
        self.f = np.zeros(2)
        self.k = 0                                      # steps taken
        net = np.array([p.g_sg, p.g_gs, p.v_sg, p.v_gs, p.filter_alpha, p.filter_kf,
                        (2 * math.pi / p.filter_period_ms) ** 2, p.time_scale])
        self._P = (tuple(_const_table(p.stn)), tuple(_const_table(p.gpe)), _sig_table(p.stn), _sig_table(p.gpe),
                   tuple(net), np.array(p.stn_from_gpe, dtype=np.int64), np.array(p.gpe_from_stn, dtype=np.int64),
                   self.iapp_stn, np.full(p.n, p.gpe.Iapp_mean), np.full(p.n, p.stn.eps_mean), self.eps_gpe)

    @property
    def t_ms(self) -> float:
        return self.k / self.num.steps_per_ms

    def rhs(self, istim: np.ndarray):
        """The compiled right-hand side at the current state (for tests)."""
        n = self.p.n
        sig = np.zeros(_NSIG * n)
        dy, df = np.zeros_like(self.y), np.zeros(2)
        _rhs(self.y, self.f, dy, df, (sig, sig.reshape(_NSIG, n), np.zeros(n), np.zeros(n)), 1.0, istim, self._P)
        return dy, df

    def advance(self, waves: np.ndarray, amp: float | np.ndarray = 0.0):
        """Take len(waves) steps with Istim = amp[j] * waves[i] on STN cell j.

        Returns (lfp, x, spike_times_ms, spike_cells): the raw and filtered LFP every
        `record_every` steps, and spikes of both populations (GPe cells are numbered from n).
        """
        n, every = self.p.n, self.num.record_every
        waves = np.ascontiguousarray(waves, dtype=float)
        amp = np.array(np.broadcast_to(np.asarray(amp, dtype=float), (n,)))
        nout = (self.k + waves.size) // every - self.k // every
        lfp, x = np.empty(nout), np.empty(nout)
        # at most one upward crossing every other step per cell; 2 per cell per ms is ample
        cap = int(2 * n * (2 + 2 * waves.size / self.num.steps_per_ms))
        st, ce = np.empty(cap, np.int64), np.empty(cap, np.int64)
        m = _advance(self.y, self.f, self.num.dt, waves, amp, self._P, self.num.spike_threshold_mv,
                     every, self.k, lfp, x, st, ce)
        if m > cap:
            raise RuntimeError("spike buffer overflow")
        self.k += waves.size
        if not (np.isfinite(self.y).all() and np.isfinite(self.f).all()):
            raise FloatingPointError(f"the state isn't finite at t = {self.t_ms:.3f} ms")
        return lfp, x, st[:m] / self.num.steps_per_ms, ce[:m]
