"""PARITY.md (a): each piece alone, JAX against the NumPy reference, float64 on the CPU.

Every cell model and every synapse kernel is driven for 1 s at dt = 0.01 ms from the build's
initial state through the JAX backend's own update functions (jaxnet.*_step, alpha/biexp_advance,
push_arrivals, gaba_step, under lax.scan) and the NumPy reference's (cortex/striatum/stn/
pallidum/thalamus.advance, synapses.KernelSet + SpikeHistory), with the same inputs.

Bound (pre-registered): max |dv| <= 1e-6 mV over every trace, every gate and synaptic S within
1e-9 (absolute), identical spike step indices.

Amended, post-hoc (PARITY.md § Amendment, dec 20 2026): per cell case, the floor is the larger of
numba vs NumPy and NumPy vs NumPy with every initial v moved by one ulp (same drive, same measures);
pass when spike steps are identical, max |dv| <= max(1e-6, 10 x dv floor) and every gate within
max(1e-9, 10 x gate floor). The amended bounds are never tighter than the pre-registered ones, so a
kernel case that passes as pre-registered passes amended too (no kernel floor is needed).
The JSON carries both verdicts: verdict_preregistered and verdict_amended_posthoc.

    scruff timeout 1800 uv run --group gpu python -m plants.parkinsons.kumaravelu2016.parity.a_pieces
"""
from __future__ import annotations

import copy
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numba  # noqa: E402
import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

from .. import jaxnet  # noqa: E402,F401  (first: it sets XLA flags before jax starts)
from .. import cortex, pallidum, stn, striatum, thalamus  # noqa: E402
from ..dbs import PulseTrain  # noqa: E402
from ..fast import run_chunk  # noqa: E402
from ..network import build  # noqa: E402
from ..params import CTX_STIM, DBS, I_APP_TH, SYNAPSES  # noqa: E402
from ..synapses import KernelSet, SpikeHistory  # noqa: E402
from .common import meta, save  # noqa: E402

V_TOL, GATE_TOL = 1e-6, 1e-9  # PARITY.md (a)
DT = 0.01
N_STEPS = 100_000  # 1 s
SEED = 2016
ON_MS, OFF_MS = 100.0, 700.0  # step current window (STN: hyperpolarise, then rebound at OFF_MS)

# Step amplitudes (uA/cm2, depolarising positive), fixed before this harness's first run.
# RS/FSI: Izhikevich rheobase near 4 (README). MSN: quiescent alone. GPe/GPi carry Iapp = 3 and
# TH Iapp = 1.2 (tonic); "below" cancels the bias (quiescent without it, README), "above" adds.
# STN fires on its own: two hyperpolarising steps, each followed by its rebound.
STEPS = {
    "ctx": {"below": 2.0, "above": 10.0},
    "str": {"below": 0.5, "above": 8.0},
    "stn": {"hyper_weak": -10.0, "hyper_strong": -30.0},
    "gp": {"below": -3.0, "above": 3.0},
    "th": {"below": -1.2, "above": 1.0},
}
POPS_OF = {"ctx": ("rs", "fsi"), "str": ("dstr", "idstr"), "stn": ("stn",), "gp": ("gpe", "gpi"), "th": ("th",)}
VOLTAGE_LIKE = {"v", "u"}  # u (Izhikevich recovery) is in mV like v; judged with the voltage bound


# ------------------------------------------------------------------ cells
def _np_cell_run(group, plant, st0, isyn, iext):
    """NumPy reference: the module's advance(), step by step. Returns (trajectory, spikes)."""
    st = copy.deepcopy(st0)
    thr = float(plant.config["spike_threshold_mv"])
    gm = plant.state_params["gm"]
    traj = {k: np.empty((N_STEPS,) + v.shape[1:]) for k, v in st.items()}
    spk = np.zeros((N_STEPS, isyn.shape[1]), bool)
    for j in range(N_STEPS):
        v_old = st["v"]
        if group == "ctx":
            spk[j] = cortex.advance(st, plant.ctx_p, isyn[j][None], iext[j][None], DT)[0]
        elif group == "str":
            striatum.advance(st, gm, isyn[j][None], DT)
        elif group == "stn":
            stn.advance(st, isyn[j][None], iext[j][None], DT, plant.config["stn_ca_gates"])
        elif group == "gp":
            pallidum.advance(st, isyn[j][None], plant.gp_iapp, DT)
        else:
            thalamus.advance(st, isyn[j][None], I_APP_TH, DT)
        if group != "ctx":  # network._run_numpy's detection: upward crossing of the threshold
            spk[j] = ((v_old < thr) & (st["v"] >= thr))[0]
        for k in traj:
            traj[k][j] = st[k][0]
    return traj, spk


def _jax_cell_run(group, plant, st0, isyn, iext):
    """JAX backend: jaxnet.<group>_step under lax.scan (batch-last arrays, one network)."""
    import jax
    import jax.numpy as jnp

    from .. import jaxnet
    be = jaxnet.Backend(plant)
    c = be.consts
    dt, thr = c["dt"], c["thr"]
    ca_calcium = plant.config["stn_ca_gates"] == "calcium"

    def body(st, x):
        i_s, i_e = x[0][:, None], x[1][:, None]
        if group == "ctx":
            new, s = jaxnet.ctx_step(st, c["ctx_p"], i_s, i_e, dt)
        elif group == "str":
            new, s = jaxnet.str_step(st, c["gm"], i_s, dt, thr)
        elif group == "stn":
            new, s = jaxnet.stn_step(st, i_s, i_e, dt, thr, ca_calcium)
        elif group == "gp":
            new, s = jaxnet.gp_step(st, i_s, c["gp_iapp"], dt, thr)
        else:
            new, s = jaxnet.th_step(st, i_s, c["th_iapp"], dt, thr)
        return new, ({k: v[:, 0] for k, v in new.items()}, s[:, 0])

    st = {k: jnp.asarray(v.T) for k, v in st0.items()}
    run = jax.jit(lambda st, xs: jax.lax.scan(body, st, xs))
    _, (traj, spk) = run(st, (jnp.asarray(isyn), jnp.asarray(iext)))
    return {k: np.asarray(v) for k, v in traj.items()}, np.asarray(spk)


def _numba_cell_run(group, plant, st0, isyn, iext):
    """numba path (fast.run_chunk, one step per call inside _numba_loop), synapses off. A constant input column
    (alpha state x = 1, decay 1, scale 1) with GE weight -isyn[j] gives each cell of the group
    isyn = 0*v - (-isyn) = isyn exactly; the external drives go through run_chunk's own i_ctx/i_dbs."""
    full = copy.deepcopy(plant.st)
    full[group] = copy.deepcopy(st0)
    ctx, s, sn, g, th = full["ctx"], full["str"], full["stn"], full["gp"], full["th"]
    lo = {"ctx": 0, "str": 20, "stn": 40, "gp": 50, "th": 70}[group]
    n_cells = isyn.shape[1]
    row_ptr = np.zeros((1, 81), np.int64)
    row_ptr[0, lo + 1:] = np.minimum(np.arange(1, 81 - lo), n_cells)
    cols = np.zeros((1, n_cells), np.int64)
    mg = np.zeros((1, n_cells))
    mge = np.zeros((1, n_cells))
    names = tuple(full[group])
    ictx = np.ascontiguousarray(iext if group == "ctx" else np.zeros((N_STEPS, 20)))
    idbs = np.ascontiguousarray(iext if group == "stn" else np.zeros((N_STEPS, 10)))
    traj3 = np.empty((len(names), N_STEPS, n_cells))
    spk = np.zeros((N_STEPS, n_cells), np.bool_)
    p = plant.ctx_p
    numba.set_num_threads(1)
    _numba_loop(
        N_STEPS, DT, float(plant.config["spike_threshold_mv"]), plant.config["stn_ca_gates"] == "calcium",
        ctx["v"], ctx["u"], p["a"], p["b"], p["c"], p["d"], float(p["v_peak"]),
        s["v"], s["m"], s["h"], s["n"], s["p"], s["s_gaba"], float(plant.state_params["gm"]),
        sn["v"], sn["m"], sn["h"], sn["n"], sn["a"], sn["b"], sn["p"], sn["q"], sn["c"], sn["d1"], sn["d2"], sn["r"], sn["ca"],
        g["v"], g["h"], g["n"], g["r"], g["ca"], plant.gp_iapp.astype(float),
        th["v"], th["h"], th["r"], float(I_APP_TH),
        row_ptr, cols, mg, mge, np.ascontiguousarray(isyn), ictx, idbs, lo,
        tuple(full[group][k] for k in names), traj3, spk)
    return {k: traj3[i] for i, k in enumerate(names)}, spk


@njit
def _numba_loop(n_steps, dt, thr, ca_calcium,
                ctx_v, ctx_u, ctx_a, ctx_b, ctx_c, ctx_d, v_peak,
                str_v, str_m, str_h, str_n, str_p, str_s, gm,
                stn_v, stn_m, stn_h, stn_n, stn_a, stn_b, stn_p, stn_q, stn_c, stn_d1, stn_d2, stn_r, stn_ca,
                gp_v, gp_h, gp_n, gp_r, gp_ca, gp_iapp, th_v, th_h, th_r, th_iapp,
                row_ptr, cols, mg, mge, isyn, ictx, idbs, lo, group_state, traj, spk_out):
    """fast.run_chunk one step at a time (to record every state), inside compiled code."""
    ones = np.ones(1)
    zeros = np.zeros(1)
    one_i = np.ones(1, np.int64)
    zero_i = np.zeros(1, np.int64)
    ax = np.ones((1, 1))
    ay = np.zeros((1, 1))
    bx = np.zeros((1, 1))
    by = np.zeros((1, 1))
    hist = np.zeros((2, 1, 80), np.bool_)
    hist_n = 0
    i_ctx = np.zeros((1, 1, 20))
    i_dbs = np.zeros((1, 1, 10))
    spikes = np.zeros((1, 1, 80), np.bool_)
    v_rec = np.zeros((0, 1, 80))
    n_cells = isyn.shape[1]
    for j in range(n_steps):
        for i in range(n_cells):
            mge[0, i] = -isyn[j, i]
        for i in range(20):
            i_ctx[0, 0, i] = ictx[j, i]
        for i in range(10):
            i_dbs[0, 0, i] = idbs[j, i]
        hist_n, _ = run_chunk(
            1, dt, thr, ca_calcium, False,
            ctx_v, ctx_u, ctx_a, ctx_b, ctx_c, ctx_d, v_peak,
            str_v, str_m, str_h, str_n, str_p, str_s, gm,
            stn_v, stn_m, stn_h, stn_n, stn_a, stn_b, stn_p, stn_q, stn_c, stn_d1, stn_d2, stn_r, stn_ca,
            gp_v, gp_h, gp_n, gp_r, gp_ca, gp_iapp, th_v, th_h, th_r, th_iapp,
            ax, ay, ones, ones, zeros, one_i, zero_i,
            bx, by, zeros, ones, ones, one_i, zero_i,
            row_ptr, cols, mg, mge, hist, hist_n,
            i_ctx, i_dbs, spikes, 0, v_rec)
        for i in range(n_cells):
            spk_out[j, i] = spikes[0, 0, lo + i]
        for k in range(len(group_state)):
            for i in range(n_cells):
                traj[k, j, i] = group_state[k][0, i]


def _compare(traj_np, spk_np, traj_jx, spk_jx, cells_of_pop):
    out = {}
    for pop, cells in cells_of_pop.items():
        r = {"max_abs": {k: float(np.abs(traj_np[k][:, cells] - traj_jx[k][:, cells]).max()) for k in traj_np}}
        s_np, s_jx = np.nonzero(spk_np[:, cells]), np.nonzero(spk_jx[:, cells])
        r["spike_steps_equal"] = bool(len(s_np[0]) == len(s_jx[0]) and all(np.array_equal(a, b) for a, b in zip(s_np, s_jx)))
        r["n_spikes"] = int(len(s_np[0]))
        r["n_spikes_jax"] = int(len(s_jx[0]))
        r["max_dv"] = max(v for k, v in r["max_abs"].items() if k in VOLTAGE_LIKE)
        gates = [v for k, v in r["max_abs"].items() if k not in VOLTAGE_LIKE]
        r["max_dgate"] = max(gates) if gates else 0.0
        r["pass"] = bool(r["max_dv"] <= V_TOL and r["max_dgate"] <= GATE_TOL and r["spike_steps_equal"])
        out[pop] = r
    return out


def _cell_cases(group, plant, t):
    """{case: (isyn (n, cells), iext (n, cells))} for one group. Current is injected as -isyn,
    except the external drives (DBS on STN, cortical pulses on RS/FSI), which use iext."""
    n_cells = 20 if group in ("ctx", "str", "gp") else 10
    zero = np.zeros((N_STEPS, n_cells))
    cases = {"no_input": (zero, zero)}
    window = ((t >= ON_MS) & (t < OFF_MS)).astype(float)[:, None]
    for name, amp in STEPS[group].items():
        drive = amp * window * np.ones((1, n_cells))
        cases[f"step_{name}_{amp:+g}"] = (zero, drive) if group == "ctx" else (-drive, zero)
    if group == "stn":
        tr = PulseTrain(1, DBS["amp"], DBS["width_ms"])
        tr.configure({"freq_hz": 130.0}, 0.0)
        cases["dbs_130hz"] = (zero, np.repeat(tr.current(t, DT), n_cells, axis=1))
    if group == "ctx":
        tr = PulseTrain(1, CTX_STIM["amp"], CTX_STIM["width_ms"])
        tr.configure({"freq_hz": 1.0}, 0.0)
        cases["ctx_pulses_1hz"] = (zero, np.repeat(tr.current(t, DT), n_cells, axis=1))
    return cases


# ------------------------------------------------------------------ kernels
def _kernel_run_np(spec, pre_spikes):
    ks = KernelSet(spec["kernel"], [spec], 1, 1, DT, "sum")
    hist = SpikeHistory(int(ks.delay_steps.max()), (1, 1))
    out = np.empty(N_STEPS)
    for j in range(N_STEPS):
        out[j] = ks.value()[0, 0]  # S at t_n, as the network reads it
        hist.push(np.array([[pre_spikes[j]]]))
        ks.advance(hist.buf[(hist.n - ks.delay_steps) % hist.length, :, np.zeros(1, int)].T)
    return out, ks


def _kernel_run_jax(spec, ks, pre_spikes):
    import jax
    import jax.numpy as jnp

    from .. import jaxnet
    kind = spec["kernel"]
    delay = jnp.asarray(ks.delay_steps, dtype=jnp.int64)
    pre = jnp.zeros(1, dtype=jnp.int64)
    scale = jnp.asarray(ks.scale)[:, None]
    dx = jnp.asarray(ks.decay_x)[:, None]
    other = jnp.asarray(ks.ratio if kind == "alpha" else ks.decay_y)[:, None]
    L = int(ks.delay_steps.max()) + 1

    def body(carry, spk):
        x, y, hist, n = carry
        s = scale * x if kind == "alpha" else scale * (x - y)
        n1 = n + 1
        hist, arr = jaxnet.push_arrivals(hist, n1, jnp.reshape(spk, (1, 1)), delay, pre)
        if kind == "alpha":
            x, y = jaxnet.alpha_advance(x, y, dx, other, arr, False)
        else:
            x, y = jaxnet.biexp_advance(x, y, dx, other, arr, False)
        return (x, y, hist, n1), s[0, 0]

    z = jnp.zeros((1, 1))
    carry = (z, z, jnp.zeros((L, 1, 1), bool), jnp.int64(0))
    _, s = jax.jit(lambda c, xs: jax.lax.scan(body, c, xs))(carry, jnp.asarray(pre_spikes))
    return np.asarray(s)


def _gaba_runs(v_trace):
    """The MSN GABA gate driven by a recorded MSN voltage: striatum.advance vs jaxnet.gaba_step."""
    import jax
    import jax.numpy as jnp

    from .. import jaxnet
    st = striatum.init_state(np.full((1, 1), v_trace[0]))
    s_np = np.empty(N_STEPS)
    for j in range(N_STEPS):
        s_np[j] = st["s_gaba"][0, 0]
        st["v"] = np.full((1, 1), v_trace[j])  # the gate update reads this step's v
        striatum.advance(st, 1.0, np.zeros((1, 1)), DT)

    def body(s, v):
        return jaxnet.gaba_step(s, v, DT), s
    _, s_jx = jax.jit(lambda s, vs: jax.lax.scan(body, s, vs))(jnp.float64(0.0), jnp.asarray(v_trace))
    return s_np, np.asarray(s_jx)


def main() -> None:
    t0 = time.time()
    t = np.arange(N_STEPS) * DT
    result = {"step": "a", "meta": meta(), "bounds": {"v_mV": V_TOL, "gate_and_S": GATE_TOL},
              "steps_uA_cm2": STEPS, "step_window_ms": [ON_MS, OFF_MS], "cells": {}, "kernels": {}}
    msn_trace = None
    for state in ("healthy", "pd"):
        plant = build({"state": state, "backend": "numpy"}, SEED)
        for group in ("ctx", "str", "stn", "gp", "th"):
            if state == "pd" and group != "str":
                continue  # only the MSN M-current (gm) differs between the states
            cells_of_pop = {p: slice(10 * i, 10 * (i + 1)) for i, p in enumerate(POPS_OF[group])}
            for case, (isyn, iext) in _cell_cases(group, plant, t).items():
                st0 = plant.st[group]
                tn, sn = _np_cell_run(group, plant, st0, isyn, iext)
                tj, sj = _jax_cell_run(group, plant, st0, isyn, iext)
                res = _compare(tn, sn, tj, sj, cells_of_pop)
                # amended floors (post-hoc): numba vs NumPy, and NumPy vs NumPy with every v0 + 1 ulp
                tb, sb = _numba_cell_run(group, plant, st0, isyn, iext)
                st_ulp = copy.deepcopy(st0)
                st_ulp["v"] = np.nextafter(st_ulp["v"], np.inf)
                tu, su = _np_cell_run(group, plant, st_ulp, isyn, iext)
                f_nb = _compare(tn, sn, tb, sb, cells_of_pop)
                f_ulp = _compare(tn, sn, tu, su, cells_of_pop)
                for pop, r in res.items():
                    key = f"{pop}/{case}" + (f"/{state}" if group == "str" else "")
                    fl = {"numba_vs_numpy": {k: f_nb[pop][k] for k in ("max_dv", "max_dgate", "spike_steps_equal")},
                          "numpy_vs_numpy_v0_plus_1ulp": {k: f_ulp[pop][k] for k in ("max_dv", "max_dgate", "spike_steps_equal")}}
                    fl["dv_floor"] = max(f_nb[pop]["max_dv"], f_ulp[pop]["max_dv"])
                    fl["gate_floor"] = max(f_nb[pop]["max_dgate"], f_ulp[pop]["max_dgate"])
                    r["floor_posthoc"] = fl
                    r["bound_posthoc"] = {"v": max(V_TOL, 10 * fl["dv_floor"]), "gate": max(GATE_TOL, 10 * fl["gate_floor"])}
                    r["pass_posthoc"] = bool(r["spike_steps_equal"] and r["max_dv"] <= r["bound_posthoc"]["v"]
                                             and r["max_dgate"] <= r["bound_posthoc"]["gate"])
                    result["cells"][key] = r
                    print(f"{key:34s} max|dv| {r['max_dv']:.2e}  max|dgate| {r['max_dgate']:.2e}  spikes {r['n_spikes']:5d} "
                          f"same steps {r['spike_steps_equal']}  {'PASS' if r['pass'] else 'FAIL'}  | floors dv {fl['dv_floor']:.2e} "
                          f"gate {fl['gate_floor']:.2e}  post-hoc {'PASS' if r['pass_posthoc'] else 'FAIL'}", flush=True)
                if group == "str" and case.startswith("step_above") and state == "healthy":
                    msn_trace = tn["v"][:, 0]  # dStr cell 0, for the GABA gate case
    # kernels: every synapse type (each kernel type with each delay the tables use)
    trains = {"train_20hz": np.isin(np.arange(N_STEPS), np.round((10.0 + 50.0 * np.arange(20)) / DT).astype(int)),
              "burst_5x200hz": np.isin(np.arange(N_STEPS), np.round((100.0 + 5.0 * np.arange(5)) / DT).astype(int))}
    for name, spec in SYNAPSES.items():
        for tname, pre in trains.items():
            s_np, ks = _kernel_run_np(spec, pre)
            s_jx = _kernel_run_jax(spec, ks, pre)
            d = float(np.abs(s_np - s_jx).max())
            key = f"{name} ({spec['kernel']}, td {spec['td']} ms)/{tname}"
            result["kernels"][key] = {"max_dS": d, "peak_S": float(s_np.max()), "pass": d <= GATE_TOL, "pass_posthoc": d <= GATE_TOL}
            print(f"{key:52s} max|dS| {d:.2e}  peak {s_np.max():.4f}  {'PASS' if d <= GATE_TOL else 'FAIL'}", flush=True)
    s_np, s_jx = _gaba_runs(msn_trace)
    d = float(np.abs(s_np - s_jx).max())
    result["kernels"]["str_gaba_gate/recorded_msn_v"] = {"max_dS": d, "peak_S": float(s_np.max()), "pass": d <= GATE_TOL,
                                                         "pass_posthoc": d <= GATE_TOL,
                                                         "trace": "dStr cell 0, healthy, step_above"}
    print(f"{'str_gaba_gate/recorded_msn_v':52s} max|dS| {d:.2e}  peak {s_np.max():.4f}  {'PASS' if d <= GATE_TOL else 'FAIL'}")
    # the pulse trains themselves (jaxnet.pulse_current vs dbs.PulseTrain.current), exact
    import jax.numpy as jnp

    from .. import jaxnet
    for label, (freq, amp, width) in {"dbs_130hz": (130.0, DBS["amp"], DBS["width_ms"]),
                                      "ctx_1hz": (1.0, CTX_STIM["amp"], CTX_STIM["width_ms"])}.items():
        tr = PulseTrain(1, amp, width)
        tr.configure({"freq_hz": freq}, 0.0)
        ref = tr.current(t, DT)[:, 0]
        p = {k: jnp.asarray(v) for k, v in jaxnet.Backend.train_params(tr).items()}
        got = np.asarray(jaxnet.pulse_current(p, jnp.asarray(t)[:, None]))[:, 0]
        result.setdefault("drives", {})[label] = {"identical_1s": bool(np.array_equal(ref, got)), "n_on_steps": int((ref > 0).sum())}
    n_fail = sum(not r["pass"] for r in result["cells"].values()) + sum(not r["pass"] for r in result["kernels"].values())
    result["n_cases"] = len(result["cells"]) + len(result["kernels"])
    result["n_fail"] = n_fail
    result["verdict"] = result["verdict_preregistered"] = "PASS" if n_fail == 0 else "FAIL"
    n_fail_ph = sum(not r["pass_posthoc"] for r in result["cells"].values()) + sum(not r["pass_posthoc"] for r in result["kernels"].values())
    result["n_fail_posthoc"] = n_fail_ph
    result["verdict_amended_posthoc"] = "PASS" if n_fail_ph == 0 else "FAIL"
    result["runtime_s"] = round(time.time() - t0, 1)
    path = save("a_pieces.json", result)
    print(f"\n(a) pre-registered {result['verdict_preregistered']}: {result['n_cases'] - n_fail}/{result['n_cases']} cases; "
          f"amended post-hoc {result['verdict_amended_posthoc']}: {result['n_cases'] - n_fail_ph}/{result['n_cases']}; drives {result['drives']}; {path}")


if __name__ == "__main__":
    main()
