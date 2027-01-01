"""The JAX backend (jaxfield.py) against the NumPy reference (model.py), float64 on the CPU.

These are wiring checks: same inputs, same numbers, one step and short runs. They say nothing about
the papers; the longer parity runs are pre-registered in PARITY.md. Skipped without jax
(`uv sync --group gpu`).
"""
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # tests never touch the GPU

from plants.parkinsons.vanalbada2009 import BGTCS, IDX, POPS, build, full_parkinsonian, healthy  # noqa: E402

needs_jax = pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="jax not installed (uv sync --group gpu)")
STEP_TOL = 1e-11   # mV or s^-1, one step
RUN_TOL = 1e-9     # over a short run

PD = full_parkinsonian()
# deliberately mixed: every kind of per-lane setting differs somewhere
MIXED = [
    healthy(),
    PD,
    PD.with_changes(nu={"rs": 0.1, "p2p2": -0.05, "ze": 0.12}, phi_n=14.0),
    PD.with_changes(theta={"z": 9.5}, sigma=3.9, alpha=170.0, beta=600.0, gamma_e=115.0),
]


def _jax(params, n=None, **kw):
    return build(params, n, backend="jax", platform="cpu", **kw)


def test_numpy_is_the_default_and_jax_stays_out():
    code = ("import sys; from plants.parkinsons.vanalbada2009 import BGTCS, build, healthy\n"
            "import adapters.grado2018_panels\n"
            "assert type(build(healthy())) is BGTCS and 'jax' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
    with pytest.raises(ValueError):
        build(healthy(), backend="torch")


@needs_jax
@pytest.mark.parametrize("method", ["exact", "euler"])
def test_one_step_from_a_random_history(method):
    """One step with every delay slot, state and stimulus different, per setting."""
    rng = np.random.default_rng(1)
    B, P = len(MIXED), len(POPS)
    jx = _jax(MIXED, noise_sd=0.0, method=method)
    L = BGTCS(PD).L
    past = rng.uniform(0, 60, (L, P, B))                    # row l: the rates l steps ago
    V, dV = rng.normal(5, 3, (P, B)), rng.normal(0, 50, (P, B))
    pe, dpe, dv = rng.uniform(0, 40, B), rng.normal(0, 100, B), rng.normal(0, 1, B)
    H = []
    for j, h in enumerate(jx._carry[4]):
        d = h.shape[0]
        a = np.empty((d, B))
        a[-np.arange(d) % d] = past[:d, j]
        H.append(a)
    jx._carry = (V, dV, pe, dpe, tuple(H), np.int64(0))
    jx.step(dv)
    for i, p in enumerate(MIXED):
        ref = BGTCS(p, noise_sd=0.0, method=method)
        ref.H[-np.arange(L) % L, :, 0] = past[:, :, i]
        ref.V, ref.dV, ref.pe, ref.dpe = V[:, i:i + 1].copy(), dV[:, i:i + 1].copy(), pe[i:i + 1].copy(), dpe[i:i + 1].copy()
        ref.step(dv[i])
        for got, want in ((jx.V[:, i], ref.V[:, 0]), (jx.pe[i], ref.pe[0])):
            np.testing.assert_allclose(got, want, rtol=0, atol=STEP_TOL, err_msg=f"lane {i}")
        for got, want in ((jx.dV[:, i], ref.dV[:, 0]), (jx.dpe[i], ref.dpe[0])):   # slopes run to 1e4 per s
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-9, err_msg=f"lane {i}")
        np.testing.assert_allclose(jx.rates()[:, i], ref.rates()[:, 0], rtol=0, atol=STEP_TOL)


@needs_jax
@pytest.mark.parametrize("method", ["exact", "euler"])
def test_same_generator_gives_the_reference_run(method):
    """600 ms, one batch, the reference's generator and a stimulus that changes every step. Euler is run
    on the healthy state, which it keeps stable at 1 ms."""
    p, n, B = (PD if method == "exact" else healthy()), 600, 3
    dv = np.random.default_rng(2).normal(0, 0.2, (n, B))
    out = _jax(p, B, rng=np.random.default_rng(7), method=method).run(n, record=POPS, stim_dv=dv, chunk_steps=250)
    rate = _jax(p, B, rng=np.random.default_rng(7), method=method).run(n, record=POPS, stim_dv=dv, what="rates")
    ref = BGTCS(p, n=B, rng=np.random.default_rng(7), method=method)
    V, R = np.empty((n, len(POPS), B)), np.empty((n, len(POPS), B))
    for k in range(n):
        ref.step(dv[k])
        V[k], R[k] = ref.V, ref.rates()
    for a in POPS:
        np.testing.assert_allclose(out[a], V[:, IDX[a]], rtol=0, atol=RUN_TOL, err_msg=a)
        np.testing.assert_allclose(rate[a], R[:, IDX[a]], rtol=0, atol=RUN_TOL, err_msg=a)


@needs_jax
def test_mixed_settings_run_as_they_do_alone():
    """Every lane its own Params in one batch, a held stimulus, no noise, off the fixed point."""
    jx = _jax(MIXED, noise_sd=0.0)
    got = jx.run(400, stim_dv=np.full(len(MIXED), 0.05))["p1"]
    for i, p in enumerate(MIXED):
        want = BGTCS(p, noise_sd=0.0).run(400, stim_dv=0.05)["p1"]
        assert np.ptp(want) > 1e-3
        np.testing.assert_allclose(got[:, i:i + 1], want, rtol=0, atol=RUN_TOL, err_msg=f"lane {i}")


@needs_jax
def test_noise_free_stays_at_the_fixed_point():
    jx = _jax(PD, 2, noise_sd=0.0)
    v0 = jx.V.copy()
    jx.run(2000, record=())
    np.testing.assert_allclose(jx.V, v0, rtol=0, atol=1e-6)


@needs_jax
def test_control_hook_closes_the_loop():
    """dv = -0.01 V_GPi, a toy law of ours: the hook sees the state at the step's start, and its state
    carries on into the next run()."""
    def law(count, V, k):
        return count + 1, -0.01 * V[IDX["p1"]]

    jx = _jax(PD, 2, rng=np.random.default_rng(3))
    a = jx.run(300, control=law, control_state=0)["p1"]
    b = jx.run(200, control=law, control_state=jx.control_state)["p1"]
    assert int(jx.control_state) == 500 and jx.t == 500
    ref, x = BGTCS(PD, n=2, rng=np.random.default_rng(3)), []
    for _ in range(500):
        ref.step(-0.01 * ref.lfp())
        x.append(ref.lfp())
    np.testing.assert_allclose(np.concatenate([a, b]), x, rtol=0, atol=RUN_TOL)


@needs_jax
def test_device_noise_belongs_to_the_lane():
    """A lane runs the same alone or beside others, whatever the chunks, the recording interval or how
    the run is split; reset() starts its noise over; the noise has mean 0 and SD 1."""
    import jax

    full = _jax(PD, 4, seeds=[1, 2, 3, 2]).run(300)["p1"]
    np.testing.assert_allclose(full[:, 1], full[:, 3], rtol=0, atol=0)
    assert not np.allclose(full[:, 0], full[:, 1])
    alone = _jax(PD, 1, seeds=[3])
    np.testing.assert_allclose(alone.run(300, chunk_steps=100, record_every=10)["p1"][:, 0], full[9::10, 2], rtol=0, atol=RUN_TOL)
    alone.reset()
    x = np.concatenate([alone.run(100)["p1"], alone.run(200)["p1"]])
    np.testing.assert_allclose(x[:, 0], full[:, 2], rtol=0, atol=RUN_TOL)
    key = jax.random.PRNGKey(5)
    z = np.asarray(jax.vmap(lambda k: jax.random.normal(jax.random.fold_in(key, k), (), "float64"))(np.arange(20000)))
    assert abs(z.mean()) < 0.03 and abs(z.std() - 1) < 0.03


@needs_jax
def test_float32_runs_and_bad_input_is_refused():
    jx = _jax(PD, 2, seeds=[0, 1], dtype="float32")
    out = jx.run(50)["p1"]
    assert out.dtype == np.float32 and jx.V.dtype == np.float32 and np.isfinite(out).all()
    slow = PD.with_changes(tau={**PD.tau, "ze": 2e-3})
    for args, kw in (((PD, 2), {}), ((PD, 2), dict(seeds=[1])), ((PD, 2), dict(seeds=[1, 2], rng=np.random.default_rng(0))),
                     (([PD, healthy()], 3), dict(noise_sd=0.0)), (([PD, slow],), dict(noise_sd=0.0)),
                     ((PD, 1), dict(noise_sd=0.0, dt=0.3e-3)), ((PD, 1), dict(noise_sd=0.0, method="rk4"))):
        with pytest.raises(ValueError):
            _jax(*args, **kw)
    for kw in (dict(record_every=7), dict(stim_dv=np.zeros((9, 2))), dict(what="U")):
        with pytest.raises(ValueError):
            jx.run(10, **kw)
