"""JAX integrator (backend "jax"): the same model, equations, parameters and forward-Euler
scheme as the numba path (fast.py) and the NumPy reference path (network.py), step for step:

  1. S of every synaptic column from the kernel states at t_n
  2. Isyn = Gsum * v - GE per cell (the input matrix, stored padded-sparse per network)
  3. forward Euler for every cell (cortex, striatum, STN, GP, TH)
  4. spike detection (Izhikevich reset; HH upward threshold crossing)
  5. push spikes into the delay buffer, deliver arrivals, propagate kernels exactly to t_{n+1}

The Plant's arrays put networks on the leading axis, (B, cells); on the device every array is
batch-last, (cells, B), so no step needs a transpose. Every operation is elementwise or a gather
within one network, so a network's run does not depend on how many run beside it. ``lax.scan`` runs the
steps in compiled chunks; the plant's state lives in NumPy arrays between ``step()`` calls, so
pulse-train phase, delay buffers, ``set_synapse_g`` and ``reset()`` work as on the other backends.
The builder (network.Plant) is shared: wiring, conductances and initial state are the same for a
seed on every backend; only this integrator differs.

dtype: float64 (default) or float32 (config ``dtype``). Pulse timing is always computed in
float64, as on the other backends. Importing this module turns on ``jax_enable_x64`` (needed for
float64 and 64-bit step counters) and, unless already set, turns off XLA's GPU memory
preallocation and FMA contraction on the CPU (see below). ``jax_platform`` ("cpu" / "gpu", default: JAX's default device) picks the device.
The equivalence test (tests/test_jax.py) holds this to the NumPy path; parity checks in
parity/ and PARITY.md.
"""
from __future__ import annotations

import os
from functools import partial
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# XLA's CPU backend contracts a*b + c into fused multiply-adds (one rounding instead of two), so
# one Izhikevich step differed bitwise from NumPy and numba in about 5 % of cells, and the
# difference grew over a 1 s run (PARITY.md (a), FSI). Capping the CPU ISA at AVX (256-bit
# vectors, no FMA) makes the CPU path round as the reference does. Only the CPU backend reads
# this flag, only if jax is not initialised yet, and an explicit --xla_cpu_max_isa wins.
if "--xla_cpu_max_isa" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_cpu_max_isa=AVX").strip()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from .params import CM, GP, I_APP_TH, MSN, STN, STR_GABA, TH  # noqa: E402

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

GROUP_ORDER = ("ctx", "str", "stn", "gp", "th")  # global cell order: ctx 0-19, str 20-39, stn 40-49, gp 50-69, th 70-79
GROUP_SLICES = {"ctx": slice(0, 20), "str": slice(20, 40), "stn": slice(40, 50), "gp": slice(50, 70), "th": slice(70, 80)}
N_ALL = 80
UNROLL = 1  # lax.scan unroll factor (speed only; results do not depend on it)
CHUNK_BYTES = 64 * 2**20  # per-chunk output budget (packed spikes, recorded voltages)


# ------------------------------------------------------------------ elementwise helpers
def sig(x):
    """1 / (1 + exp(-x)) with the same arithmetic as fast._sig (and overflow-free)."""
    e = jnp.exp(-jnp.abs(x))
    return jnp.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def xexp(x, k):
    """x / (1 - exp(-x/k)) with its limit k at x = 0 (gap.msn_rate_singularities)."""
    nz = x != 0.0
    xs = jnp.where(nz, x, 1.0)
    return jnp.where(nz, xs / -jnp.expm1(-xs / k), k)


# ------------------------------------------------------------------ cells (one forward-Euler step each)
def ctx_step(st: dict, p: dict, isyn, iext, dt):
    """Cortex, Izhikevich RS + FSI (cortex.advance). Returns (state, spikes)."""
    v, u = st["v"], st["u"]
    dv = 0.04 * v * v + 5.0 * v + 140.0 - u - isyn + iext
    du = p["a"] * (p["b"] * v - u)
    v = v + dt * dv
    u = u + dt * du
    spk = v >= p["v_peak"]
    return {"v": jnp.where(spk, p["c"], v), "u": jnp.where(spk, u + p["d"], u)}, spk


def gaba_step(s, v, dt):
    """Striatal collateral GABA gate (syn.str_str -> gap.str_gaba_form), driven by the MSN's own v."""
    return s + dt * (2.0 * (1.0 + jnp.tanh(v / 4.0)) * (1.0 - s) - s / STR_TAU_I)


def str_step(st: dict, gm, isyn, dt, thr):
    """Striatal MSNs (striatum.advance), with the GABA gate. Returns (state, spikes)."""
    v, m, h, n, p = st["v"], st["m"], st["h"], st["n"], st["p"]
    i_ion = (MSN_GL * (v - MSN_EL) + MSN_GNA * m ** 3 * h * (v - MSN_ENA)
             + MSN_GK * n ** 4 * (v - MSN_EK) + gm * p * (v - MSN_EM))
    am = 0.32 * xexp(v + 54.0, 4.0)
    bm = 0.28 * xexp(-(v + 27.0), 5.0)
    ah = 0.128 * jnp.exp((-v - 50.0) / 18.0)
    bh = 4.0 / (1.0 + jnp.exp((-v - 27.0) / 5.0))
    an = 0.032 * xexp(v + 52.0, 5.0)
    bn = 0.5 * jnp.exp((-v - 57.0) / 40.0)
    ap = 3.209e-4 * xexp(v + 30.0, 9.0)
    bp = 3.209e-4 * xexp(-(v + 30.0), 9.0)
    vn = v + dt * (-i_ion - isyn) / CM
    out = {
        "v": vn,
        "m": m + dt * (am * (1.0 - m) - bm * m),
        "h": h + dt * (ah * (1.0 - h) - bh * h),
        "n": n + dt * (an * (1.0 - n) - bn * n),
        "p": p + dt * (ap * (1.0 - p) - bp * p),
        "s_gaba": gaba_step(st["s_gaba"], v, dt),
    }
    return out, (v < thr) & (vn >= thr)


def stn_step(st: dict, isyn, idbs, dt, thr, ca_calcium: bool):
    """STN (stn.advance); ca_calcium picks the [Ca]i reading of r_inf and d2_inf (gap.stn_ca_gates)."""
    v, ca = st["v"], st["ca"]
    eca = S_ECA_K * jnp.log(S_CA_O / jnp.maximum(ca, 1e-9))
    m, h, n, a, bb = st["m"], st["h"], st["n"], st["a"], st["b"]
    p, q, c, d1, d2, r = st["p"], st["q"], st["c"], st["d1"], st["d2"], st["r"]
    i_na = S_GNA * m ** 3 * h * (v - S_ENA)
    i_k = S_GK * n ** 4 * (v - S_EK)
    i_a = S_GA * a ** 2 * bb * (v - S_EA)
    i_L = S_GL_CA * c ** 2 * d1 * d2 * (v - eca)
    i_T = S_GT * p ** 2 * q * (v - eca)
    i_cak = S_GCAK * r ** 2 * (v - S_ECAK)
    i_l = S_GL * (v - S_EL)
    i_ion = i_na + i_k + i_a + i_L + i_T + i_cak + i_l
    if ca_calcium:
        d2i = sig(-(ca - 0.1) / 0.02)
        ri = sig((ca - 0.17) / 0.08)
    else:
        d2i = sig(-(v + 0.1) / 0.02)
        ri = sig((v + 0.17) / 0.08)
    vn = v + dt * (-i_ion - isyn + idbs) / CM
    out = {
        "v": vn,
        "m": m + dt * (sig((v + 40.0) / 8.0) - m) / (0.2 + 3.0 * sig(-(v + 53.0) / 0.7)),
        "h": h + dt * (sig(-(v + 45.5) / 6.4) - h) / (24.5 / (jnp.exp((v + 50.0) / 15.0) + jnp.exp(-(v + 50.0) / 16.0))),
        "n": n + dt * (sig((v + 41.0) / 14.0) - n) / (11.0 / (jnp.exp((v + 40.0) / 40.0) + jnp.exp(-(v + 40.0) / 50.0))),
        "a": a + dt * (sig((v + 45.0) / 14.7) - a) / (1.0 + sig(-(v + 40.0) / 0.5)),
        "b": bb + dt * (sig(-(v + 90.0) / 7.5) - bb) / (200.0 / (jnp.exp((v + 60.0) / 30.0) + jnp.exp(-(v + 40.0) / 10.0))),
        "p": p + dt * (sig((v + 56.0) / 6.7) - p) / (5.0 + 0.33 / (jnp.exp((v + 27.0) / 10.0) + jnp.exp(-(v + 102.0) / 15.0))),
        "q": q + dt * (sig(-(v + 85.0) / 5.8) - q) / (400.0 / (jnp.exp((v + 50.0) / 15.0) + jnp.exp(-(v + 50.0) / 16.0))),
        "c": c + dt * (sig((v + 30.6) / 5.0) - c) / (45.0 + 10.0 / (jnp.exp((v + 27.0) / 20.0) + jnp.exp(-(v + 50.0) / 15.0))),
        "d1": d1 + dt * (sig(-(v + 60.0) / 7.5) - d1) / (400.0 + 500.0 / (jnp.exp((v + 40.0) / 15.0) + jnp.exp(-(v + 20.0) / 20.0))),
        "d2": d2 + dt * (d2i - d2) / S_TAU_D2,
        "r": r + dt * (ri - r) / S_TAU_R,
        "ca": ca + dt * (S_CA_IN * (i_L + i_T) - S_CA_DECAY * ca),
    }
    return out, (v < thr) & (vn >= thr)


def gp_step(st: dict, isyn, iapp, dt, thr):
    """GPe + GPi (pallidum.advance). Returns (state, spikes)."""
    v, ca, h, n, r = st["v"], st["ca"], st["h"], st["n"], st["r"]
    i_ca = G_GCA * sig((v + 35.0) / 2.0) ** 2 * (v - G_ECA)
    i_t = G_GT * sig((v + 57.0) / 2.0) ** 3 * r * (v - G_ET)
    i_ion = (G_GL * (v - G_EL) + G_GK * n ** 4 * (v - G_EK)
             + G_GNA * sig((v + 37.0) / 10.0) ** 3 * h * (v - G_ENA)
             + i_t + i_ca + G_GAHP * (v - G_EAHP) * ca / (ca + G_K1))
    tau_hn = 0.05 + 0.27 * sig(-(v + 40.0) / 12.0)
    vn = v + dt * (-i_ion - isyn + iapp) / CM
    out = {
        "v": vn,
        "n": n + dt * G_PHI_N * (sig((v + 50.0) / 14.0) - n) / tau_hn,
        "h": h + dt * G_PHI_H * (sig(-(v + 58.0) / 12.0) - h) / tau_hn,
        "r": r + dt * (sig(-(v + 70.0) / 2.0) - r) / G_TAU_R,
        "ca": ca + dt * G_CA_EPS * (-i_ca - i_t - G_CA_KCA * ca),
    }
    return out, (v < thr) & (vn >= thr)


def th_step(st: dict, isyn, iapp, dt, thr):
    """TH (thalamus.advance). Returns (state, spikes)."""
    v, h, r = st["v"], st["h"], st["r"]
    i_ion = (T_GL * (v - T_EL) + T_GNA * sig((v + 37.0) / 7.0) ** 3 * h * (v - T_ENA)
             + T_GK * (0.75 * (1.0 - h)) ** 4 * (v - T_EK)
             + T_GT * sig((v + 60.0) / 6.2) ** 2 * r * (v - T_ET))
    tau_h = 1.0 / (0.128 * jnp.exp(-(v + 46.0) / 18.0) + 4.0 * sig((v + 23.0) / 5.0))
    vn = v + dt * (-i_ion - isyn + iapp) / CM
    out = {
        "v": vn,
        "h": h + dt * (sig(-(v + 41.0) / 4.0) - h) / tau_h,
        "r": r + dt * (sig(-(v + 84.0) / 4.0) - r) / (0.15 * (28.0 + jnp.exp(-(v + 25.0) / 10.5))),
    }
    return out, (v < thr) & (vn >= thr)


# ------------------------------------------------------------------ synapses
def alpha_advance(x, y, decay, ratio, arr, last_mode: bool):
    """Exact alpha propagation by dt, then this step's arrivals (synapses.KernelSet.advance)."""
    xn = decay * (x + ratio * y)
    yn = decay * y
    if last_mode:
        return jnp.where(arr, 0.0, xn), jnp.where(arr, 1.0, yn)
    return xn, yn + arr.astype(yn.dtype)


def biexp_advance(x, y, decay_x, decay_y, arr, last_mode: bool):
    """Exact bi-exponential propagation by dt, then this step's arrivals."""
    xn = decay_x * x
    yn = decay_y * y
    if last_mode:
        return jnp.where(arr, 1.0, xn), jnp.where(arr, 1.0, yn)
    a = arr.astype(xn.dtype)
    return xn + a, yn + a


def push_arrivals(hist, n_new, spk_cells_by_net, delay, pre):
    """Write this step's spikes (cells, B) into ring slot n_new % L of hist (L, cells, B) and read
    the arrivals of every synaptic column: spikes of cell pre[c] emitted delay[c] steps ago
    (synapses.SpikeHistory). Returns (hist, arrivals (n_cols, B))."""
    L = hist.shape[0]
    hist = lax.dynamic_update_index_in_dim(hist, spk_cells_by_net, n_new % L, 0)
    return hist, hist[(n_new - delay) % L, pre]


def synaptic_current(s_all, v, cols, mg, e_col):
    """Isyn = Gsum v - GE for one cell group (batch-last: s_all (n_cols, B), v (n, B), cols and
    mg (K, n, B), e_col (n_cols, 1) the reversal of each column). Gsum and GE are summed over each
    row's inputs in increasing column order, as fast.py; the GE weight mg * E equals the builder's
    E * (g W) exactly."""
    K, n, B = cols.shape
    flat = cols.reshape(K * n, B)
    sg = jnp.take_along_axis(s_all, flat, axis=0).reshape(K, n, B)
    mge = mg * jnp.take_along_axis(jnp.broadcast_to(e_col, s_all.shape), flat, axis=0).reshape(K, n, B)
    g = mg[0] * sg[0]
    ge = mge[0] * sg[0]
    for k in range(1, K):
        g = g + mg[k] * sg[k]
        ge = ge + mge[k] * sg[k]
    return g * v - ge


def pulse_current(train: dict, t):
    """PulseTrain.current at one time t (float64) -> per network, float64 (same comparisons as dbs.py)."""
    rel = t - train["origin"]
    phase = jnp.mod(rel, train["period"])
    active = train["on"] & (rel >= -1e-9) & (phase < train["width"] - 1e-6)
    return jnp.where(active, train["amp"], 0.0)


# ------------------------------------------------------------------ the network step
def network_step(carry, j, consts, trains, n_step0, drive, *, last_mode, ca_calcium, rec):
    """One time step of B networks, every array batch-last. carry = (st, ax, ay, bx, by, hist, n)."""
    st, ax, ay, bx, by, hist, n = carry
    c = consts
    dt, thr = c["dt"], c["thr"]
    dtype = ax.dtype
    t = (n_step0 + j).astype(jnp.float64) * c["dt64"]  # pulse timing in float64 on every backend
    i_dbs = drive["dbs"] if "dbs" in drive else pulse_current(trains["dbs"], t).astype(dtype)[None, :]
    i_ctx = drive["ctx"] if "ctx" in drive else pulse_current(trains["ctx"], t).astype(dtype)[None, :]
    # 1. S per column at t_n; 2. Isyn
    s_all = jnp.concatenate([c["a_scale"] * ax, c["b_scale"] * (bx - by), st["str"]["s_gaba"]], axis=0)
    isyn = {g: synaptic_current(s_all, st[g]["v"], c["cols"][g], c["mg"][g], c["e_col"]) for g in GROUP_ORDER}
    # 3-4. cells
    new, spk = {}, {}
    new["ctx"], spk["ctx"] = ctx_step(st["ctx"], c["ctx_p"], isyn["ctx"], i_ctx, dt)
    new["str"], spk["str"] = str_step(st["str"], c["gm"], isyn["str"], dt, thr)
    new["stn"], spk["stn"] = stn_step(st["stn"], isyn["stn"], i_dbs, dt, thr, ca_calcium)
    new["gp"], spk["gp"] = gp_step(st["gp"], isyn["gp"], c["gp_iapp"], dt, thr)
    new["th"], spk["th"] = th_step(st["th"], isyn["th"], c["th_iapp"], dt, thr)
    spikes = jnp.concatenate([spk[g] for g in GROUP_ORDER], axis=0)  # (80, B)
    # 5. delay buffer, arrivals, exact kernel propagation to t_{n+1}
    n1 = n + 1
    hist, arr = push_arrivals(hist, n1, spikes, c["delay"], c["pre"])  # arr (n_cols, B)
    na = ax.shape[0]
    ax, ay = alpha_advance(ax, ay, c["a_decay"], c["a_ratio"], arr[:na], last_mode)
    bx, by = biexp_advance(bx, by, c["b_decay_x"], c["b_decay_y"], arr[na:], last_mode)
    out = {"spk": jnp.packbits(spikes, axis=0, bitorder="little")}  # (10, B) uint8
    if rec:
        out["v"] = jnp.concatenate([new[g]["v"] for g in GROUP_ORDER], axis=0)
    return (new, ax, ay, bx, by, hist, n1), out


@partial(jax.jit, static_argnames=("n_steps", "last_mode", "ca_calcium", "rec", "unroll"))
def run_chunk(carry, consts, trains, drive, n_step0, *, n_steps, last_mode, ca_calcium, rec, unroll=1):
    """n_steps steps of B networks in one compiled scan. drive: {} or per-step injected-current
    arrays {"dbs": (n, 10, B), "ctx": (n, 20, B)} that replace the pulse trains."""
    xs = {"j": jnp.arange(n_steps, dtype=jnp.int64), "drive": drive}

    def body(cr, x):
        return network_step(cr, x["j"], consts, trains, n_step0, x["drive"],
                            last_mode=last_mode, ca_calcium=ca_calcium, rec=rec)
    return lax.scan(body, carry, xs, length=n_steps, unroll=unroll)


# ------------------------------------------------------------------ host side
def ell_inputs(M: np.ndarray, n_cells: int):
    """Per-network padded rows of the input matrices, per cell group: {group: (cols, mg)}, each
    (K_group, cells, B), and the reversal potential of every column, e_col (n_cols,).
    Within a row the inputs are in increasing column order (as fast.sparse_inputs); padding has
    weight 0 and column 0. Checks that mge = E[col] * mg, i.e. one reversal per column."""
    B = M.shape[0]
    mg_full, mge_full = M[:, :n_cells], M[:, n_cells:]
    nz = (mg_full != 0) | (mge_full != 0)
    e_col = np.zeros(M.shape[2])
    b_i, r_i, c_i = np.nonzero(nz)
    e = mge_full[b_i, r_i, c_i] / mg_full[b_i, r_i, c_i]
    e_col[c_i] = e
    e_col = np.round(e_col, 9)  # the tables' reversals are exact decimals (0, -80, -85)
    if not np.array_equal(e_col[c_i], np.round(e, 9)) or not np.array_equal(mg_full * e_col[None, None, :], mge_full):
        raise ValueError("mge != mg * E[col]; the jax path needs one reversal per column")
    out = {}
    for g, sl in GROUP_SLICES.items():
        K = max(1, int(nz[:, sl].sum(axis=2).max()))
        n = sl.stop - sl.start
        cols = np.zeros((K, n, B), np.int64)
        mg = np.zeros((K, n, B))
        for b in range(B):
            for i in range(n):
                c = np.nonzero(nz[b, sl.start + i])[0]
                cols[:c.size, i, b] = c
                mg[:c.size, i, b] = mg_full[b, sl.start + i, c]
        out[g] = (cols, mg)
    return out, e_col


def device_for(platform: str | None):
    return jax.devices(platform)[0] if platform else jax.devices()[0]


class Backend:
    """Device-side constants of one Plant (rebuilt when its input matrices change)."""

    def __init__(self, plant):
        cfg = plant.config
        self.dtype = np.dtype(cfg["dtype"])
        self.device = device_for(cfg["jax_platform"])
        f = lambda x: np.asarray(x, dtype=self.dtype)
        col = lambda x: f(x)[:, None]  # per cell or column, broadcast over networks
        a, bx = plant.alpha, plant.biexp
        ell, e_col = ell_inputs(plant.M, N_ALL)
        consts = {
            "dt": f(plant.dt), "dt64": np.float64(plant.dt), "thr": f(cfg["spike_threshold_mv"]),
            "ctx_p": {**{k: col(plant.ctx_p[k]) for k in ("a", "b", "c", "d")}, "v_peak": f(plant.ctx_p["v_peak"])},
            "gm": f(plant.state_params["gm"]), "gp_iapp": col(plant.gp_iapp), "th_iapp": f(I_APP_TH),
            "a_scale": col(a.scale), "a_decay": col(a.decay_x), "a_ratio": col(a.ratio),
            "b_scale": col(bx.scale), "b_decay_x": col(bx.decay_x), "b_decay_y": col(bx.decay_y),
            "delay": np.concatenate([a.delay_steps, bx.delay_steps]).astype(np.int64),
            "pre": np.concatenate([plant.alpha_pre, plant.biexp_pre]).astype(np.int64),
            "cols": {g: ell[g][0] for g in ell}, "mg": {g: f(ell[g][1]) for g in ell}, "e_col": col(e_col),
        }
        self.consts = jax.device_put(consts, self.device)
        self.static = dict(last_mode=bool(a.last), ca_calcium=cfg["stn_ca_gates"] == "calcium")

    def put(self, x):
        return jax.device_put(x, self.device)

    def carry_from(self, plant):
        """The Plant's state (B-leading NumPy arrays) as a batch-last device carry."""
        f = lambda x: np.ascontiguousarray(np.asarray(x, dtype=self.dtype).T)
        st = {g: {k: f(v) for k, v in plant.st[g].items()} for g in GROUP_ORDER}
        hist = np.ascontiguousarray(plant.hist.buf.transpose(0, 2, 1))  # (L, cells, B)
        return self.put((st, f(plant.alpha.x), f(plant.alpha.y), f(plant.biexp.x), f(plant.biexp.y),
                         hist, np.int64(plant.hist.n)))

    @staticmethod
    def carry_to(plant, carry) -> None:
        """Write a device carry back into the Plant's B-leading NumPy arrays."""
        st, ax, ay, bx, by, hist, n = jax.device_get(carry)
        back = lambda x: np.ascontiguousarray(np.asarray(x).T)
        for g in GROUP_ORDER:
            for k, v in st[g].items():
                plant.st[g][k] = back(v)
        plant.alpha.x, plant.alpha.y = back(ax), back(ay)
        plant.biexp.x, plant.biexp.y = back(bx), back(by)
        plant.hist.buf = np.ascontiguousarray(np.asarray(hist).transpose(0, 2, 1))
        plant.hist.n = int(n)

    @staticmethod
    def train_params(train) -> dict[str, np.ndarray]:
        on = np.isfinite(train.period)
        return {"on": on, "origin": np.where(on, train.origin, 0.0), "period": np.where(on, train.period, 1.0),
                "amp": train.amp.astype(np.float64), "width": train.width.astype(np.float64)}


def unpack_spikes(packed: np.ndarray):
    """(n, 10, B) uint8 (little bit order) -> (step, network, cell) indices, sorted as np.nonzero
    of an (n, B, 80) array."""
    k, byte, b = np.nonzero(packed)
    bits = np.unpackbits(packed[k, byte, b][:, None], axis=1, bitorder="little")
    r, bit = np.nonzero(bits)
    k, b, cell = k[r], b[r], byte[r] * 8 + bit
    order = np.lexsort((cell, b, k))
    return k[order], b[order], cell[order]


def chunk_steps(B: int, rec_itemsize: int) -> int:
    per_step = B * (N_ALL // 8) + (B * N_ALL * rec_itemsize if rec_itemsize else 0)
    return int(max(1000, min(50000, CHUNK_BYTES // per_step // 1000 * 1000)))


def run(plant, n_steps: int, arrays: dict) -> dict[str, Any]:
    """Plant._run for backend "jax": advance n_steps and return what Plant._collect returns."""
    if plant._jax is None:
        plant._jax = Backend(plant)
    be: Backend = plant._jax
    cfg, dt, B = plant.config, plant.dt, plant.B
    rec_every = max(1, int(round(cfg["record_every_ms"] / dt))) if cfg["record_v"] else 0
    chunk = chunk_steps(B, be.dtype.itemsize if rec_every else 0)
    trains = be.put({"dbs": be.train_params(plant.dbs), "ctx": be.train_params(plant.ctx)})
    carry = be.carry_from(plant)
    spikes_out, v_out = [], []
    for c0 in range(0, n_steps, chunk):
        c1 = min(n_steps, c0 + chunk)
        n = c1 - c0
        t = (plant.n_step + np.arange(n)) * dt
        drive = {}
        for key, train, cells in (("dbs", plant.dbs, 10), ("ctx", plant.ctx, 20)):
            if arrays[key] is not None:
                x = plant._drive(train, arrays[key], t, c0, c1)
                x = np.broadcast_to(x, (n, B, cells)).transpose(0, 2, 1)
                drive[key] = np.ascontiguousarray(x, dtype=be.dtype)
        hist_n0 = plant.hist.n
        carry, ys = run_chunk(carry, be.consts, trains, be.put(drive), be.put(np.int64(plant.n_step)),
                              n_steps=n, rec=bool(rec_every), unroll=UNROLL, **be.static)
        k, b_idx, cell = unpack_spikes(np.asarray(ys["spk"]))
        spikes_out.append((t[k] + dt, b_idx, cell))
        if rec_every:
            keep = (hist_n0 + np.arange(n) + 1) % rec_every == 0
            v_out.append(np.asarray(ys["v"])[keep].transpose(0, 2, 1))
        plant.n_step += n
        plant.hist.n = hist_n0 + n
    Backend.carry_to(plant, carry)
    vv = np.concatenate(v_out) if rec_every and v_out else None
    return plant._collect(n_steps, spikes_out, vv, rec_every)
