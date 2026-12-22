"""Network: connectivity (seeded), state, and the forward-Euler integrator.

``build(config, seed)`` returns a Plant. Arrays are shaped (n_networks, cells): several
independent networks (each with its own seed stream) can run side by side, e.g. one per DBS
frequency or one per trial, for little extra cost.

Layout. The 80 cells of a network sit in one global order, POPULATIONS x 10:
rs 0-9, fsi 10-19, dstr 20-29, idstr 30-39, stn 40-49, gpe 50-59, gpi 60-69, th 70-79.
Populations that share a cell model are integrated together as one group:
ctx = rs+fsi (cortex.py), str = dstr+idstr (striatum.py), stn (stn.py), gp = gpe+gpi
(pallidum.py), th (thalamus.py). Every synaptic input is a column of S (kernel state per
synapse type and presynaptic cell, plus the striatal GABA gates); two matrix products give
each cell's total conductance and conductance-weighted reversal, so
Isyn = Gsum * v - GE (Tables 2-10; summing over inputs is our reading).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import cortex, pallidum, stn, striatum, thalamus
from .dbs import PulseTrain
from .params import (
    CTX_STIM, DBS, FAN_IN, FSI, GP_STN_RECEIVERS, I_APP_GPE, I_APP_GPI, I_APP_TH, N_CELLS,
    POPULATIONS, RS, STATES, STR_GABA, make_config, synapses_for,
)
from .synapses import KernelSet, SpikeHistory

N = N_CELLS
OFFSET = {p: i * N for i, p in enumerate(POPULATIONS)}  # first global index of each population
N_TOTAL = N * len(POPULATIONS)
GROUPS = {"ctx": ("rs", "fsi"), "str": ("dstr", "idstr"), "stn": ("stn",), "gp": ("gpe", "gpi"), "th": ("th",)}
HH_GROUPS = ("str", "stn", "gp", "th")


def _sl(group: str) -> slice:
    pops = GROUPS[group]
    return slice(OFFSET[pops[0]], OFFSET[pops[-1]] + N)


# ------------------------------------------------------------------ connectivity
def _pick(rng: np.random.Generator, k: int, exclude: int | None = None) -> np.ndarray:
    """k distinct presynaptic indices out of 10 (§2.1-2.2; without replacement is our reading)."""
    pool = np.array([j for j in range(N) if j != exclude])
    return rng.choice(pool, size=k, replace=False)


def _matrix(rows: list) -> np.ndarray:
    w = np.zeros((N, N))
    for i, pre in enumerate(rows):
        w[i, list(pre)] = 1.0
    return w


def connectivity(rng: np.random.Generator, mode: str) -> dict[str, np.ndarray]:
    """Weight matrices W[post, pre] (0/1) for one network, keyed by projection.

    mode "paper": §2 -- random intra-CTX and intra-Str wiring, the rest deterministic
    (ring neighbours: our choice; the paper gives no pattern beyond Fig. 1B).
    mode "random": every projection drawn at random with the same fan-in (§4.1, Fig. 8G-I).
    """
    rec = list(GP_STN_RECEIVERS)  # §2.4, Fig. 1B (params.py)

    def ring(offsets):
        return _matrix([[(i + o) % N for o in offsets] for i in range(N)])

    def rand(k, recurrent=False):
        return _matrix([_pick(rng, k, exclude=i if recurrent else None) for i in range(N)])

    w = {
        "fsi_rs": rand(FAN_IN["fsi_rs"]),  # Table 8: 4 random FSI
        "rs_fsi": rand(FAN_IN["rs_fsi"]),  # Table 10: 4 random RS
        "dstr_dstr": rand(STR_GABA["fan_in"]["dstr"], recurrent=True),  # §2.2, Table 6
        "idstr_idstr": rand(STR_GABA["fan_in"]["idstr"], recurrent=True),  # §2.2, Table 6
        "idstr_gpe": np.ones((N, N)),  # Table 3: all idStr
        "dstr_gpi": np.ones((N, N)),  # Table 4: all dStr
    }
    if mode == "random":
        for name, k, recurrent in (("th_rs", 1, False), ("rs_dstr", 1, False), ("rs_idstr", 1, False),
                                   ("rs_stn", FAN_IN["rs_stn"], False), ("gpe_stn", FAN_IN["gpe_stn"], False),
                                   ("gpe_gpe", FAN_IN["gpe_gpe"], True), ("gpe_gpi", FAN_IN["gpe_gpi"], False),
                                   ("gpi_th", 1, False)):
            w[name] = rand(k, recurrent)
        stn_gpe = [_pick(rng, FAN_IN["stn_gp"]) if i in rec else [] for i in range(N)]
        stn_gpi = [_pick(rng, FAN_IN["stn_gp"]) if i in rec else [] for i in range(N)]
    else:
        eye = np.eye(N)
        w["th_rs"] = eye  # Table 8: 1 TH -> 1 RS
        w["rs_dstr"] = eye  # Table 6: 1 RS -> 1 MSN
        w["rs_idstr"] = eye
        w["rs_stn"] = ring((0, 1))  # STN i <- RS {i, i+1}
        w["gpe_stn"] = ring((0, 1))  # STN i <- GPe {i, i+1}
        w["gpe_gpe"] = ring((-1, 1))  # GPe i <- GPe {i-1, i+1}
        w["gpe_gpi"] = ring((0, 1))  # GPi i <- GPe {i, i+1}
        w["gpi_th"] = eye  # Table 2: 1 GPi -> 1 TH
        # receiver k <- STN {2k, 2k+1}: every STN cell reaches one GPe and one GPi receiver
        pairs = {r: [2 * k, 2 * k + 1] for k, r in enumerate(rec)}
        stn_gpe = stn_gpi = [pairs.get(i, []) for i in range(N)]
    w["stn_gpe"] = _matrix(stn_gpe)
    w["stn_gpi"] = _matrix(stn_gpi)
    return w


# the projection (weight matrix) each synapse type uses
W_OF = {
    "th_rs": "th_rs", "fsi_rs": "fsi_rs", "rs_fsi": "rs_fsi", "rs_dstr": "rs_dstr", "rs_idstr": "rs_idstr",
    "rs_stn_ampa": "rs_stn", "rs_stn_nmda": "rs_stn", "gpe_stn": "gpe_stn",
    "stn_gpe_ampa": "stn_gpe", "stn_gpe_nmda": "stn_gpe", "gpe_gpe": "gpe_gpe", "idstr_gpe": "idstr_gpe",
    "stn_gpi": "stn_gpi", "gpe_gpi": "gpe_gpi", "dstr_gpi": "dstr_gpi", "gpi_th": "gpi_th",
}


# ------------------------------------------------------------------ plant
class Plant:
    """The cortex-basal ganglia-thalamus network. Use build(config, seed)."""

    def __init__(self, config: dict[str, Any], seed: int):
        self.config = cfg = make_config(config)
        self.seed = int(seed)
        self.dt = float(cfg["dt"])
        self.B = int(cfg["n_networks"])
        state = dict(STATES[cfg["state"]])  # Table 11
        state.update({k: v for k, v in cfg["overrides"].items() if k in state})
        self.state_params = state
        self.syn = syn = synapses_for(cfg)  # the faithful table unless a candidate flag is on
        self.alpha_names = [n for n, s in syn.items() if s["kernel"] == "alpha"]
        self.biexp_names = [n for n, s in syn.items() if s["kernel"] == "biexp"]

        conn_rngs = [np.random.default_rng(c.spawn(2)[0]) for c in self._seed_children()]
        ws = [connectivity(r, cfg["connectivity"]) for r in conn_rngs]
        self.W = {k: np.stack([w[k] for w in ws]) for k in ws[0]}

        # per-cell conductances of the STN -> GPe/GPi synapses (width: our choice, see params.py)
        hw = float(cfg["uniform_halfwidth"])
        u_gpe = np.stack([r.uniform(1 - hw, 1 + hw, N) for r in conn_rngs])
        u_gpi = np.stack([r.uniform(1 - hw, 1 + hw, N) for r in conn_rngs])
        self.g = {}
        for name, s in syn.items():
            if name == "rs_dstr":
                g = state["gcostr_direct"]  # Table 11
            elif name == "gpe_gpe":
                g = state["ggege"]  # Table 11
            elif name.startswith("stn_gpe"):
                g = s["g_mean"] * u_gpe
            elif name == "stn_gpi":
                g = s["g_mean"] * u_gpi
            else:
                g = s["g"]
            self.g[name] = np.broadcast_to(np.asarray(g, dtype=float), (self.B, N)).copy()
        if "g_cosn_nmda" in cfg["overrides"]:
            self.g["rs_stn_nmda"][:] = cfg["overrides"]["g_cosn_nmda"]  # §4.1, Fig. 9C-D

        # cell parameters of the stacked groups
        self.ctx_p = {k: np.repeat([RS[k], FSI[k]], N) for k in ("a", "b", "c", "d")} | {"v_peak": RS["v_peak"]}
        self.gp_iapp = np.repeat([I_APP_GPE, I_APP_GPI], N)  # Tables 3-4

        # synapses: kernel families, delay buffer, and the input matrices
        self.alpha = KernelSet("alpha", [syn[n] for n in self.alpha_names], N, self.B, self.dt, cfg["synapse_summation"])
        self.biexp = KernelSet("biexp", [syn[n] for n in self.biexp_names], N, self.B, self.dt, cfg["synapse_summation"])
        pre_index = lambda names: np.concatenate([OFFSET[syn[n]["pre"]] + np.arange(N) for n in names])
        self.alpha_pre, self.biexp_pre = pre_index(self.alpha_names), pre_index(self.biexp_names)
        max_delay = int(max(self.alpha.delay_steps.max(), self.biexp.delay_steps.max()))
        self.hist = SpikeHistory(max_delay, (self.B, N_TOTAL))
        self._assemble()

        self.dbs = PulseTrain(self.B, DBS["amp"], DBS["width_ms"])  # §2.6
        self.ctx = PulseTrain(self.B, CTX_STIM["amp"], CTX_STIM["width_ms"])  # §3
        self.reset()

    def _assemble(self) -> None:
        """Input matrices M_g, M_gE of shape (B, 80, n_cols): Gsum = M_g @ S, GE = M_gE @ S."""
        names = self.alpha_names + self.biexp_names
        cols = len(names) * N + 2 * N
        mg = np.zeros((self.B, N_TOTAL, cols))
        mge = np.zeros((self.B, N_TOTAL, cols))
        for k, name in enumerate(names):
            s = self.syn[name]
            rows = slice(OFFSET[s["post"]], OFFSET[s["post"]] + N)
            block = self.g[name][:, :, None] * self.W[W_OF[name]]
            mg[:, rows, k * N:(k + 1) * N] = block
            mge[:, rows, k * N:(k + 1) * N] = s["E"] * block
        c0 = len(names) * N  # striatal GABA gates: Table 6, ggaba = 0.1/N with N = fan-in
        for j, p in enumerate(("dstr", "idstr")):
            rows = slice(OFFSET[p], OFFSET[p] + N)
            block = STR_GABA["g_total"] / STR_GABA["fan_in"][p] * self.W[f"{p}_{p}"]
            mg[:, rows, c0 + j * N:c0 + (j + 1) * N] = block
            mge[:, rows, c0 + j * N:c0 + (j + 1) * N] = STR_GABA["E"] * block
        self.M = np.concatenate([mg, mge], axis=1)  # (B, 160, n_cols): one matmul per step
        self._sparse = None  # rebuilt lazily for the numba path
        self._jax = None  # device constants of the jax path (jaxnet.Backend), rebuilt lazily

    # -------------------------------------------------------------- public API
    def reset(self) -> None:
        """Back to the initial conditions of this seed (our choice; the paper gives no values)."""
        cfg = self.config
        jit = float(cfg["v0_jitter_mv"])
        rngs = [np.random.default_rng(c.spawn(2)[1]) for c in self._seed_children()]
        v0 = cfg["v0"] + np.stack([r.uniform(-jit, jit, N_TOTAL) for r in rngs])  # one draw per cell
        self.st = {
            "ctx": cortex.init_state(self.ctx_p, (self.B, 2 * N)),
            "str": striatum.init_state(v0[:, _sl("str")]),
            "stn": stn.init_state(v0[:, _sl("stn")], cfg["stn_ca_gates"]),
            "gp": pallidum.init_state(v0[:, _sl("gp")]),
            "th": thalamus.init_state(v0[:, _sl("th")]),
        }
        self.alpha.reset()
        self.biexp.reset()
        self.hist.reset()
        self.dbs.reset()
        self.ctx.reset()
        self.n_step = 0

    def _seed_children(self) -> list:
        """One SeedSequence per network; network b uses stream b % seed_streams (default: its own).

        Each network gets its own copy of its stream's SeedSequence. ``spawn()`` advances the object
        it's called on, so handing networks b and b + seed_streams the same object would give the
        second one different children: different wiring, conductances and initial state."""
        n = int(self.config["seed_streams"] or self.B)
        kids = np.random.SeedSequence(self.seed).spawn(n)
        return [np.random.SeedSequence(kids[b % n].entropy, spawn_key=kids[b % n].spawn_key)
                for b in range(self.B)]

    @property
    def t_ms(self) -> float:
        return self.n_step * self.dt

    def set_synapse_g(self, name: str, value) -> None:
        """Change a synapse's g during a run (e.g. the NMDA block of §4.1: set_synapse_g('rs_stn_nmda', 0))."""
        self.g[name][:] = value
        self._assemble()

    def step(self, duration_ms: float, stim: dict | None = None) -> dict[str, Any]:
        """Advance by duration_ms; return the spikes (and optional voltages) of the interval.

        stim: {"dbs": X, "ctx": X}, X = None (off), a pulse-train dict {"freq_hz", "amp",
        "width_ms"} (scalars or one value per network), or an array of injected current per
        time step, shape (n_steps,), (n_steps, B) or (n_steps, B, cells). "dbs" goes to every
        STN cell (§2.6); "ctx" to every RS and FSI cell (§3; our reading). A pulse train keeps
        its phase across calls (our choice; the paper gives no onset or phase).

        Returns {"t_start_ms", "t_end_ms", "spikes": {pop: {"t", "net", "cell"}}} plus
        {"v": {pop: (n_samples, B, 10)}, "v_dt_ms"} when config["record_v"] is on.
        """
        stim = stim or {}
        unknown = set(stim) - {"dbs", "ctx"}
        if unknown:
            raise KeyError(f"unknown stim keys {sorted(unknown)}; use 'dbs' and 'ctx'")
        n_steps = int(round(duration_ms / self.dt))
        t0 = self.t_ms
        arrays = {}
        for key, train in (("dbs", self.dbs), ("ctx", self.ctx)):
            x = stim.get(key)
            if isinstance(x, np.ndarray):
                if x.shape[0] != n_steps:
                    raise ValueError(f"stim[{key!r}] has {x.shape[0]} steps, expected {n_steps}")
                train.configure(None, t0)
                arrays[key] = x
            else:
                train.configure(x, t0)
                arrays[key] = None
        return self._run(n_steps, arrays)

    # -------------------------------------------------------------- integrator
    def _drive(self, train: PulseTrain, arr, t: np.ndarray, i0: int, i1: int) -> np.ndarray:
        """Injected current for steps i0..i1 of this call -> (n, B, 1 or cells)."""
        if arr is None:
            return train.current(t, self.dt)[:, :, None]
        x = arr[i0:i1]
        if x.ndim == 1:
            x = x[:, None]
        return x[:, :, None] if x.ndim == 2 else x

    def _run(self, n_steps: int, arrays: dict) -> dict[str, Any]:
        if self.config["backend"] == "numba":
            return self._run_fast(n_steps, arrays)
        if self.config["backend"] == "jax":
            from . import jaxnet  # imported only here: the core never needs jax
            return jaxnet.run(self, n_steps, arrays)
        return self._run_numpy(n_steps, arrays)

    def _run_fast(self, n_steps: int, arrays: dict) -> dict[str, Any]:
        """The compiled path (fast.py): same equations and update order as _run_numpy."""
        import numba

        from . import fast
        cfg = self.config
        numba.set_num_threads(max(1, min(int(cfg["threads"]), numba.config.NUMBA_NUM_THREADS)))
        dt = self.dt
        if self._sparse is None:
            self._sparse = fast.sparse_inputs(self.M, N_TOTAL)
        row_ptr, cols, mg, mge = self._sparse
        st, a, bx = self.st, self.alpha, self.biexp
        rec_every = max(1, int(round(cfg["record_every_ms"] / dt))) if cfg["record_v"] else 0
        chunk = 20000
        spikes_out, v_out = [], []
        for c0 in range(0, n_steps, chunk):
            c1 = min(n_steps, c0 + chunk)
            n = c1 - c0
            t = (self.n_step + np.arange(n)) * dt
            i_dbs = np.ascontiguousarray(np.broadcast_to(self._drive(self.dbs, arrays["dbs"], t, c0, c1), (n, self.B, N)))
            i_ctx = np.ascontiguousarray(np.broadcast_to(self._drive(self.ctx, arrays["ctx"], t, c0, c1), (n, self.B, 2 * N)))
            spk = np.zeros((n, self.B, N_TOTAL), dtype=np.bool_)
            v_rec = np.zeros((n // rec_every + 1 if rec_every else 0, self.B, N_TOTAL))
            ctx, s, sn, g, th = st["ctx"], st["str"], st["stn"], st["gp"], st["th"]
            hist_n, n_rec = fast.run_chunk(
                n, dt, float(cfg["spike_threshold_mv"]), cfg["stn_ca_gates"] == "calcium", a.last,
                ctx["v"], ctx["u"], self.ctx_p["a"], self.ctx_p["b"], self.ctx_p["c"], self.ctx_p["d"], float(self.ctx_p["v_peak"]),
                s["v"], s["m"], s["h"], s["n"], s["p"], s["s_gaba"], float(self.state_params["gm"]),
                sn["v"], sn["m"], sn["h"], sn["n"], sn["a"], sn["b"], sn["p"], sn["q"], sn["c"], sn["d1"], sn["d2"], sn["r"], sn["ca"],
                g["v"], g["h"], g["n"], g["r"], g["ca"], self.gp_iapp.astype(float),
                th["v"], th["h"], th["r"], float(I_APP_TH),
                a.x, a.y, a.scale, a.decay_x, a.ratio, a.delay_steps, self.alpha_pre,
                bx.x, bx.y, bx.scale, bx.decay_x, bx.decay_y, bx.delay_steps, self.biexp_pre,
                row_ptr, cols, mg, mge, self.hist.buf, self.hist.n,
                i_ctx, i_dbs, spk, rec_every, v_rec)
            self.hist.n = int(hist_n)
            self.n_step += n
            if rec_every:
                v_out.append(v_rec[:n_rec])
            k, b_idx, cell = np.nonzero(spk)
            spikes_out.append((t[k] + dt, b_idx, cell))
        return self._collect(n_steps, spikes_out, np.concatenate(v_out) if rec_every and v_out else None, rec_every)

    def _collect(self, n_steps, spikes_out, vv, rec_every) -> dict[str, Any]:
        t_all = np.concatenate([x[0] for x in spikes_out])
        b_all = np.concatenate([x[1] for x in spikes_out])
        c_all = np.concatenate([x[2] for x in spikes_out])
        out = {"t_start_ms": self.t_ms - n_steps * self.dt, "t_end_ms": self.t_ms, "spikes": {}}
        for p in POPULATIONS:
            m = (c_all >= OFFSET[p]) & (c_all < OFFSET[p] + N)
            out["spikes"][p] = {"t": t_all[m], "net": b_all[m], "cell": c_all[m] - OFFSET[p]}
        if rec_every:
            vv = vv if vv is not None else np.zeros((0, self.B, N_TOTAL))
            out["v"] = {p: vv[:, :, OFFSET[p]:OFFSET[p] + N] for p in POPULATIONS}
            out["v_dt_ms"] = rec_every * self.dt
        return out

    def _run_numpy(self, n_steps: int, arrays: dict) -> dict[str, Any]:
        """The NumPy reference path."""
        cfg = self.config
        dt, thr = self.dt, float(cfg["spike_threshold_mv"])
        st, M, hist = self.st, self.M, self.hist
        alpha, biexp = self.alpha, self.biexp
        ca_gates, gm = cfg["stn_ca_gates"], self.state_params["gm"]
        rec_every = max(1, int(round(cfg["record_every_ms"] / dt))) if cfg["record_v"] else 0
        sl = {g: _sl(g) for g in GROUPS}
        chunk = 5000
        spikes_out, v_out = [], []

        for c0 in range(0, n_steps, chunk):
            c1 = min(n_steps, c0 + chunk)
            t = (self.n_step + np.arange(c1 - c0)) * dt
            i_dbs = self._drive(self.dbs, arrays["dbs"], t, c0, c1)
            i_ctx = self._drive(self.ctx, arrays["ctx"], t, c0, c1)
            spk_buf = np.zeros((c1 - c0, self.B, N_TOTAL), dtype=bool)
            for j in range(c1 - c0):
                # synaptic currents from the kernel states at t_n
                s_all = np.concatenate([alpha.value(), biexp.value(), st["str"]["s_gaba"]], axis=1)
                ge = np.matmul(M, s_all[:, :, None])[:, :, 0]
                v = np.concatenate([st["ctx"]["v"], st["str"]["v"], st["stn"]["v"], st["gp"]["v"], st["th"]["v"]], axis=1)
                isyn = ge[:, :N_TOTAL] * v - ge[:, N_TOTAL:]
                # cells (forward Euler)
                spk = spk_buf[j]
                spk[:, sl["ctx"]] = cortex.advance(st["ctx"], self.ctx_p, isyn[:, sl["ctx"]], i_ctx[j], dt)
                striatum.advance(st["str"], gm, isyn[:, sl["str"]], dt)
                stn.advance(st["stn"], isyn[:, sl["stn"]], i_dbs[j], dt, ca_gates)
                pallidum.advance(st["gp"], isyn[:, sl["gp"]], self.gp_iapp, dt)
                thalamus.advance(st["th"], isyn[:, sl["th"]], I_APP_TH, dt)
                for gname in HH_GROUPS:  # our choice, the paper gives no value: upward crossing of the threshold
                    s_ = sl[gname]
                    spk[:, s_] = (v[:, s_] < thr) & (st[gname]["v"] >= thr)
                self.n_step += 1
                # deliver spikes after their delays, then propagate the kernels to t_{n+1}
                hist.push(spk)
                n_now = hist.n
                buf = hist.buf
                alpha.advance(buf[(n_now - alpha.delay_steps) % hist.length, :, self.alpha_pre].T)
                biexp.advance(buf[(n_now - biexp.delay_steps) % hist.length, :, self.biexp_pre].T)
                if rec_every and self.n_step % rec_every == 0:
                    v_out.append(np.concatenate([st[g]["v"] for g in GROUPS], axis=1))
            k, b_idx, cell = np.nonzero(spk_buf)
            spikes_out.append((t[k] + dt, b_idx, cell))  # a spike found at the end of step n is stamped t_{n+1}

        vv = (np.array(v_out) if v_out else np.zeros((0, self.B, N_TOTAL))) if rec_every else None
        return self._collect(n_steps, spikes_out, vv, rec_every)

def build(config: dict[str, Any] | None, seed: int) -> Plant:
    """A Plant for config (see params.DEFAULTS; e.g. {"state": "pd"}) and seed."""
    return Plant(config or {}, seed)
