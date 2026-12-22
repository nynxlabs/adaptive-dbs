"""The JAX path (jaxnet.py) against the NumPy reference path (network._run_numpy), on the CPU in
float64, as test_fast.py holds the numba path.

Tolerance: identical spike times (same time step) and every state variable within 1e-8 in
absolute value after two step() calls. Skipped when jax isn't installed (`uv sync --group gpu`).
"""
import importlib.util
import math
import os
import subprocess
import sys

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # tests never touch the GPU

from plants.parkinsons.kumaravelu2016 import build  # noqa: E402
from plants.parkinsons.kumaravelu2016.params import SYNAPSES  # noqa: E402
from plants.parkinsons.kumaravelu2016.synapses import alpha_kernel  # noqa: E402

STATE_TOL = 1e-8
HAS_JAX = importlib.util.find_spec("jax") is not None
needs_jax = pytest.mark.skipif(not HAS_JAX, reason="jax not installed (uv sync --group gpu)")
JAX = {"backend": "jax", "jax_platform": "cpu"}


def _run(cfg, backend_cfg, steps, seed=5):
    plant = build({**cfg, **backend_cfg}, seed)
    outs = [plant.step(ms, stim) for ms, stim in steps]
    return plant, outs


def _sorted(sp):
    order = np.lexsort((sp["cell"], sp["net"], sp["t"]))
    return {k: sp[k][order] for k in ("t", "net", "cell")}


def _assert_same(ref, other, check_v=True):
    (pa, outs_a), (pb, outs_b) = ref, other
    for x, y in zip(outs_a, outs_b):
        for pop in x["spikes"]:
            sx, sy = _sorted(x["spikes"][pop]), _sorted(y["spikes"][pop])
            for key in ("t", "net", "cell"):
                np.testing.assert_array_equal(sx[key], sy[key], err_msg=f"{pop}.{key}")
            if check_v:
                np.testing.assert_allclose(x["v"][pop], y["v"][pop], rtol=0, atol=STATE_TOL, err_msg=pop)
    for group in pa.st:
        for var in pa.st[group]:
            np.testing.assert_allclose(pa.st[group][var], pb.st[group][var], rtol=0, atol=STATE_TOL, err_msg=f"{group}.{var}")
    for ks in ("alpha", "biexp"):
        for var in ("x", "y"):
            np.testing.assert_allclose(getattr(getattr(pa, ks), var), getattr(getattr(pb, ks), var), rtol=0, atol=STATE_TOL)
    np.testing.assert_array_equal(pa.hist.buf, pb.hist.buf)
    assert pa.hist.n == pb.hist.n and pa.n_step == pb.n_step


STEPS = [(60.0, {"dbs": {"freq_hz": [0.0, 130.0]}, "ctx": {"freq_hz": 20.0}}),
         (40.0, None)]  # a second call: delay buffers and pulse phase carry over


@needs_jax
@pytest.mark.parametrize("extra", [
    {},
    {"synapse_summation": "last", "stn_ca_gates": "voltage", "state": "healthy"},
])
def test_jax_matches_numpy(extra):
    cfg = {"state": "pd", "n_networks": 2, "record_v": True, "record_every_ms": 0.5, **extra}
    ref = _run(cfg, {"backend": "numpy"}, STEPS)
    _assert_same(ref, _run(cfg, JAX, STEPS))
    assert sum(len(ref[1][0]["spikes"][p]["t"]) for p in ref[1][0]["spikes"]) > 100  # not trivially silent


@pytest.mark.parametrize("backend", [
    {"backend": "numpy"}, {"backend": "numba"},
    pytest.param(JAX, marks=needs_jax),
])
def test_alpha_peak_norm_candidate(backend):
    """cand.alpha_peak_norm: every alpha amplitude x e (so the kernel peaks at gbar_syn), nothing else."""
    base = build({"backend": backend["backend"]}, 0)
    cand = build({"backend": backend["backend"], "candidate_alpha_peak_norm": True}, 0)
    np.testing.assert_allclose(cand.alpha.scale, base.alpha.scale * math.e, rtol=1e-15)
    np.testing.assert_array_equal(cand.biexp.scale, base.biexp.scale)
    for name in cand.alpha_names:  # the candidate's alpha peaks (at t - td = tau) at the printed gbar_syn
        s = cand.syn[name]
        t = np.linspace(0.0, 10 * s["tau"], 100001)
        assert alpha_kernel(t, s["gbar"], s["tau"]).max() == pytest.approx(base.syn[name]["gbar"], rel=1e-9)


@needs_jax
def test_alpha_peak_norm_candidate_backends_agree():
    """The candidate gives the same run on all three backends."""
    cfg = {"state": "healthy", "n_networks": 2, "candidate_alpha_peak_norm": True, "record_v": True}
    steps = [(50.0, {"ctx": {"freq_hz": 40.0}}), (30.0, None)]
    ref = _run(cfg, {"backend": "numpy"}, steps)
    _assert_same(ref, _run(cfg, {"backend": "numba"}, steps))
    _assert_same(ref, _run(cfg, JAX, steps))
    default = _run({**cfg, "candidate_alpha_peak_norm": False}, {"backend": "numpy"}, steps)
    assert not np.array_equal(default[0].st["ctx"]["v"], ref[0].st["ctx"]["v"])  # the flag acts


@needs_jax
def test_jax_set_synapse_g_reset_and_array_drive():
    """set_synapse_g mid-run, injected-current arrays, then reset() back to the seed's start."""
    cfg = {"state": "pd", "n_networks": 2, "record_v": True}
    rng = np.random.default_rng(1)
    drive = rng.uniform(0.0, 20.0, size=(2000, 2, 10))

    def go(backend_cfg):
        plant = build({**cfg, **backend_cfg}, 3)
        o1 = plant.step(30.0, {"ctx": {"freq_hz": 50.0}})
        plant.set_synapse_g("rs_stn_nmda", 0.0)
        o2 = plant.step(20.0, {"dbs": drive, "ctx": np.full(2000, 5.0)})
        first = (plant, [o1, o2])
        plant.reset()  # reset() restores the state, not a changed g (on every backend)
        plant.set_synapse_g("rs_stn_nmda", SYNAPSES["rs_stn_nmda"]["g"])
        o3 = plant.step(30.0, {"ctx": {"freq_hz": 50.0}})
        return first, o1, o3

    (ref, r1, r3), (jx, j1, j3) = go({"backend": "numpy"}), go(JAX)
    _assert_same((ref[0], ref[1]), (jx[0], jx[1]))
    for pop in j1["spikes"]:  # after reset the run repeats exactly
        np.testing.assert_array_equal(_sorted(j1["spikes"][pop])["t"], _sorted(j3["spikes"][pop])["t"])
        np.testing.assert_array_equal(_sorted(r3["spikes"][pop])["t"], _sorted(j3["spikes"][pop])["t"])


@needs_jax
def test_jax_network_does_not_depend_on_batch():
    """Network 0 runs bit for bit the same alone and beside two others (no step mixes networks)."""
    steps = [(40.0, {"dbs": {"freq_hz": 130.0}, "ctx": {"freq_hz": 20.0}}), (20.0, None)]
    p1, o1 = _run({"state": "pd", "n_networks": 1}, JAX, steps)
    p3, o3 = _run({"state": "pd", "n_networks": 3}, JAX, steps)
    for g in p1.st:
        for var in p1.st[g]:
            np.testing.assert_array_equal(p1.st[g][var][0], p3.st[g][var][0], err_msg=f"{g}.{var}")
    for a, b in zip(o1, o3):
        for pop in a["spikes"]:
            m = b["spikes"][pop]["net"] == 0
            np.testing.assert_array_equal(_sorted(a["spikes"][pop])["t"], np.sort(b["spikes"][pop]["t"][m]))


@needs_jax
def test_jax_float32_runs():
    """float32 runs, keeps its dtype, and stays close to float64 over a short run."""
    steps = [(30.0, {"dbs": {"freq_hz": 130.0}})]
    p32, o32 = _run({"state": "pd", "dtype": "float32"}, JAX, steps)
    p64, o64 = _run({"state": "pd"}, JAX, steps)
    assert p32.st["stn"]["v"].dtype == np.float32
    assert all(np.isfinite(p32.st[g][k]).all() for g in p32.st for k in p32.st[g])
    n32 = sum(len(o32[0]["spikes"][p]["t"]) for p in o32[0]["spikes"])
    n64 = sum(len(o64[0]["spikes"][p]["t"]) for p in o64[0]["spikes"])
    assert n64 > 0 and abs(n32 - n64) <= 0.1 * n64


def test_float32_needs_jax_backend():
    with pytest.raises(ValueError):
        build({"dtype": "float32"}, 0)


def test_core_never_imports_jax():
    """The core (numba and numpy backends) works without importing jax."""
    code = ("import sys; from plants.parkinsons.kumaravelu2016 import build; "
            "build({'backend': 'numpy'}, 0).step(1.0); build({}, 0).step(1.0); "
            "assert 'jax' not in sys.modules, 'jax imported'")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("backend", [
    {"backend": "numpy"}, {"backend": "numba"},
    pytest.param(JAX, marks=needs_jax),
])
def test_pulse_due_at_a_frequency_change_fires_the_stn(backend):
    """A pulse due exactly when a controller changes the frequency is delivered on every backend:
    each DBS pulse evokes one STN spike (dbs.model), network 1 with no change as the control."""
    p = build({"state": "pd", "n_networks": 2, **backend}, 3)
    outs = [p.step(20.0, {"dbs": {"freq_hz": [50.0, 50.0]}}), p.step(5.0, {"dbs": {"freq_hz": [40.0, 50.0]}})]
    t = np.concatenate([o["spikes"]["stn"]["t"] for o in outs])
    net = np.concatenate([o["spikes"]["stn"]["net"] for o in outs])
    n = [int(((net == b) & (t > 20.0) & (t < 23.0)).sum()) for b in (0, 1)]
    assert n == [10, 10]


@pytest.mark.parametrize("backend", [{"backend": "numba"}, pytest.param(JAX, marks=needs_jax)])
def test_backends_agree_across_frequency_changes(backend):
    """Changes while a pulse is due, running and over: the same currents, spikes and state as NumPy."""
    steps = [(20.0, {"dbs": {"freq_hz": [50.0, 130.0]}}), (20.1, {"dbs": {"freq_hz": [100.0, 45.0]}}),
             (15.0, {"dbs": {"freq_hz": [155.0, 180.0]}}), (10.0, {"dbs": {"freq_hz": [0.0, 60.0]}})]
    cfg = {"state": "pd", "n_networks": 2, "record_v": True}
    _assert_same(_run(cfg, {"backend": "numpy"}, steps), _run(cfg, backend, steps))
