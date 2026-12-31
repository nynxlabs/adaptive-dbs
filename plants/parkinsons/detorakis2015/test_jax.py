"""The JAX backend (jaxfield.py) against the NumPy reference (model.py), float64 on the CPU.

These are wiring checks: same inputs, same numbers, one step and short runs. They say nothing about
the paper; the longer parity runs are pre-registered in PARITY.md. Skipped without jax
(`uv sync --group gpu`).
"""
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # tests never touch the GPU

from controllers.parkinsons.detorakis2015.field_proportional import FieldProportional  # noqa: E402
from plants.parkinsons.detorakis2015 import Params, STNGPeField, build  # noqa: E402

needs_jax = pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="jax not installed (uv sync --group gpu)")
STEP_TOL = 1e-10   # spk/s, one step
RUN_TOL = 1e-7     # spk/s, over a short run

# deliberately mixed: delays, kernels, couplings, noise and initial history all differ somewhere
MIXED = [
    Params(),
    Params(c1=0.166 * 0.65, c2=0.09 * 0.65, K12=20.0),
    Params(c1=0.166 * 1.35, c2=0.09 * 1.35, K21=50.0, K22=1.0),
    Params(sigma_units="normalized", mu2_mm=13.25, delay_rounding="floor", noise_units="second"),
    Params(delay_index="to_next", quadrature="riemann", noise=False),
    Params(init="uniform", init_rate=50.0, tau1=7.0, tau2=12.0),
    Params(init="const", init_rate=20.0, noise_std_abs=2.0, w22_form="off"),
    Params(init="uniform", init_rate=50.0, c1=0.166 * 0.65, c2=0.09 * 0.65),
]
SEEDS = [21, 22, 23, 21, 25, 26, 27, 26]


def _jax(params=None, lanes=1, **kw):
    return build(params, lanes, backend="jax", platform="cpu", **kw)


def _reference(p, seed, n, u=None, ctrl=None, **kw):
    m = STNGPeField(p, seed=seed, **kw)
    z = np.empty((n, 2, m.lanes, m.n))
    for k in range(n):
        uk = None if u is None else u[k]
        if ctrl is not None:
            uk = ctrl(m.z1)
        z[k] = m.step(uk)
    return z


def test_numpy_is_the_default_and_jax_stays_out():
    code = ("import sys; from plants.parkinsons.detorakis2015 import build, STNGPeField\n"
            "assert type(build()) is STNGPeField and 'jax' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
    with pytest.raises(ValueError):
        build(backend="torch")


@needs_jax
def test_one_step_from_a_random_history():
    """One step with every delay slot and node different, per setting (a transposed kernel or a
    delay off by one shows here)."""
    rng = np.random.default_rng(1)
    jx = _jax(MIXED, seed=SEEDS)
    H, B, n = jx._H, len(MIXED), jx.n
    h1, h2 = rng.uniform(0, 300, (H, B, n)), rng.uniform(0, 400, (H, B, n))  # row l: l steps ago
    u = rng.normal(0, 50, (B, n))
    slot = -np.arange(H) % H
    a, b = np.empty((H, n, B)), np.empty((H, n, B))
    a[slot], b[slot] = h1.transpose(0, 2, 1), h2.transpose(0, 2, 1)
    jx._carry = (a, b, jx._carry[2])
    z1, z2 = jx.step(u)
    for i, p in enumerate(MIXED):
        ref = STNGPeField(p, seed=SEEDS[i])
        s = -np.arange(ref.H) % ref.H
        ref.h1[s, 0], ref.h2[s, 0] = h1[:ref.H, i], h2[:ref.H, i]
        r1, r2 = ref.step(u[i:i + 1])
        np.testing.assert_allclose(z1[i], r1[0], rtol=0, atol=STEP_TOL, err_msg=f"lane {i}")
        np.testing.assert_allclose(z2[i], r2[0], rtol=0, atol=STEP_TOL, err_msg=f"lane {i}")


@needs_jax
def test_short_run_mixed_settings_and_seeds():
    """300 ms with per-node stimulation: each lane is the reference with that Params and seed."""
    n = 300
    u = np.random.default_rng(2).normal(0, 20, (n, len(MIXED), 10))
    out = _jax(MIXED, seed=SEEDS).run(n, u, record="nodes", chunk_steps=110)
    for i, p in enumerate(MIXED):
        z = _reference(p, SEEDS[i], n, u[:, i:i + 1])
        np.testing.assert_allclose(out["z1"][:, i], z[:, 0, 0], rtol=0, atol=RUN_TOL, err_msg=f"lane {i}")
        np.testing.assert_allclose(out["z2"][:, i], z[:, 1, 0], rtol=0, atol=RUN_TOL, err_msg=f"lane {i}")


@needs_jax
@pytest.mark.parametrize("init", ["zero", "uniform"])
def test_int_seed_is_the_references_lane_layout(init):
    """seed=int: one generator for all lanes, with per-lane K and alpha, as the panels use it."""
    p, n, B = Params(init=init, init_rate=30.0), 200, 3
    K = {"K12": np.array([20.0, 30.0, 40.0]), "K22": 2.0}
    alpha = np.random.default_rng(3).uniform(0, 1, (B, 10))
    u = np.random.default_rng(4).normal(0, 20, (n, B, 1))   # one light source per lane
    z = _reference(p, 9, n, u, lanes=B, K=K, alpha=alpha)
    jx = _jax(p, B, seed=9, K=K, alpha=alpha)
    out = jx.run(n, u)
    np.testing.assert_allclose(out["z1"], z[:, 0].mean(-1), rtol=0, atol=RUN_TOL)
    np.testing.assert_allclose(out["z2"], z[:, 1].mean(-1), rtol=0, atol=RUN_TOL)
    np.testing.assert_allclose(jx.z1, z[-1, 0], rtol=0, atol=RUN_TOL)
    jx.reset()
    np.testing.assert_array_equal(jx.run(n, u)["z1"], out["z1"])


@needs_jax
@pytest.mark.parametrize("mode,kc,T", [("spatial", 2.0, 0), ("spatial", 6.0, 7), ("single", 6.5, 0)])
def test_control_hook_matches_field_proportional(mode, kc, T):
    """The paper's laws (Eq. 2, 5, 6) through the hook against FieldProportional around the reference."""
    from plants.parkinsons.detorakis2015.parity.common import proportional

    law, s0 = proportional(kc, lanes=2, n=10, mode=mode, delay_steps=T)
    out = _jax(Params(), 2, seed=5).run(300, control=law, control_state=s0)
    z = _reference(Params(), 5, 300, lanes=2, ctrl=FieldProportional(kc, mode=mode, delay_steps=T))
    np.testing.assert_allclose(out["z1"], z[:, 0].mean(-1), rtol=0, atol=RUN_TOL)


@needs_jax
@pytest.mark.parametrize("rng", ["numpy", "jax"])
def test_lane_chunk_and_record_independence(rng):
    """A lane runs the same alone or beside others, whatever the chunks and the recording interval."""
    full = _jax(MIXED, seed=SEEDS, rng=rng).run(120)
    jx = _jax([MIXED[5]], seed=[SEEDS[5]], rng=rng)
    a, b = jx.run(40, record_every=10), jx.run(80, record_every=10, chunk_steps=20)
    np.testing.assert_allclose(np.concatenate([a["z1"], b["z1"]])[:, 0], full["z1"][9::10, 5], rtol=0, atol=RUN_TOL)
    np.testing.assert_allclose(np.concatenate([a["t_ms"], b["t_ms"]]), full["t_ms"][9::10])


@needs_jax
@pytest.mark.parametrize("rng", ["numpy", "jax"])
def test_each_population_gets_its_own_noise(rng):
    """With the couplings off, each Euler step inverts to the noise every node got: STN and GPe
    each have their own spread, and draws are independent between populations, nodes, lanes and
    steps. The NumPy draws come back number for number."""
    p, n, lanes = Params(K12=0.0, K21=0.0, K22=0.0), 25, 60
    out = _jax(p, lanes, seed=list(range(lanes)), rng=rng).run(n, record="nodes")
    got = []
    for z, tau, m, b, mean, scale in (
            (out["z1"], p.tau1, p.m1, p.b1, p.w_cortex * p.cortex_mean, p.w_cortex),
            (out["z2"], p.tau2, p.m2, p.b2, -p.w_striatum * p.striatum_mean, -p.w_striatum)):
        prev = np.concatenate([np.zeros((1, lanes, 10)), z[:-1]])
        S = prev + (z - prev) * tau / p.dt
        got.append((-m / 4 * np.log((m * b / S - b) / (m - b)) - mean) / (scale * np.sqrt(p.input_variance)))
    z = np.stack(got, 1)   # (steps, 2, lanes, nodes)
    if rng == "numpy":
        want = np.stack([np.random.default_rng(s).standard_normal((n, 2, 10)) for s in range(lanes)], 2)
        np.testing.assert_allclose(z, want, rtol=0, atol=1e-6)
    # 15,000 samples per population: standard errors of about 0.008 (mean, correlations) and 0.006 (spread)
    assert np.abs(z.mean((0, 2, 3))).max() < 0.05
    assert np.abs(z.std((0, 2, 3)) - 1).max() < 0.04
    for a, b in ((z[:, 0], z[:, 1]), (z[..., 1:], z[..., :-1]), (z[:, :, 1:], z[:, :, :-1]), (z[1:], z[:-1])):
        assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.05


@needs_jax
def test_float32_same_noise():
    """1 s in float32 with the reference's noise, two settings: within 2e-3 spk/s at every node and step."""
    ps, seeds = [Params(), Params(c1=0.166 * 0.65, c2=0.09 * 0.65)], [31, 32]
    out = _jax(ps, seed=seeds, dtype="float32").run(1000, record="nodes")
    for i, p in enumerate(ps):
        z = _reference(p, seeds[i], 1000)
        np.testing.assert_allclose(out["z1"][:, i], z[:, 0, 0], rtol=0, atol=2e-3)
        np.testing.assert_allclose(out["z2"][:, i], z[:, 1, 0], rtol=0, atol=2e-3)


@needs_jax
def test_device_keys_do_not_depend_on_how_they_are_built():
    """All seeds in one call give the keys that one call per seed gives (PARITY.md, § Results)."""
    import jax

    seeds = [0, 1, 5063, 2**31]
    np.testing.assert_array_equal(jax.vmap(jax.random.PRNGKey)(np.array(seeds)),
                                  np.stack([np.asarray(jax.random.PRNGKey(s)) for s in seeds]))


@needs_jax
def test_float32_runs_and_bad_input_is_refused():
    out = _jax(lanes=2, dtype="float32").run(20)
    assert out["z1"].dtype == np.float32 and np.isfinite(out["z1"]).all()
    for bad in (dict(params=[Params(), Params(dt=0.5)], seed=[0, 1]), dict(params=[Params(), Params(m=120)], seed=[0, 1]),
                dict(params=[Params(), Params()], seed=0), dict(params=Params(), lanes=3, seed=[0, 1]), dict(rng="mt")):
        with pytest.raises(ValueError):
            _jax(**bad)
    jx = _jax(lanes=2)
    for kw in (dict(record="all"), dict(record_every=7), dict(u=np.zeros((9, 2, 1)))):
        with pytest.raises(ValueError):
            jx.run(10, **kw)
