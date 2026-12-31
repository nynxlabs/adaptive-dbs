"""The JAX backend (jaxrate.py) against the NumPy reference (model.py), float64 on the CPU.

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

from plants.parkinsons.holgado2010 import Params, STNGPeRate, build  # noqa: E402

needs_jax = pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="jax not installed (uv sync --group gpu)")
STEP_TOL = 1e-11   # spk/s, one step
RUN_TOL = 1e-8     # spk/s, over a short run
U2 = 60 / 139.4

# deliberately mixed: every per-lane setting differs somewhere
MIXED = [
    Params(u2_sign=-1.0),
    Params(u2_sign=-1.0, c12=2.5, c21=12.0, tau1=5.0, tau2=16.0),
    Params(u2_sign=-1.0, d11=1.0, d12=8.0, d21=3.0, d22=0.1),
    Params(u2_sign=-1.0, delay_interp="hold"),
    Params(u2_sign=1.0, c11=0.5, g1=4.0, g2=100.0),
    Params(u2_sign=-1.0, history="fixed_point", M1=250.0, B1=20.0, M2=350.0, B2=60.0),
]


def _jax(params=None, lanes=1, **kw):
    return build(params, lanes, backend="jax", platform="cpu", **kw)


def _drive(t):
    """A fast striatal tone and a cortical step, as join2026_panels' Scenario 2 has them."""
    import jax.numpy as jnp
    return jnp.where(t <= 100.0, 27.0, 80.0), U2 + 2.0 * jnp.sin(2 * jnp.pi * 50.0 * t / 1000.0)


def _drive_np(t):
    return np.where(t <= 100.0, 27.0, 80.0), U2 + 2.0 * np.sin(2 * np.pi * 50.0 * t / 1000.0)


def test_numpy_is_the_default_and_jax_stays_out():
    code = ("import sys; from plants.parkinsons.holgado2010 import build, STNGPeRate\n"
            "assert type(build()) is STNGPeRate and 'jax' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
    with pytest.raises(ValueError):
        build(backend="torch")


@needs_jax
def test_one_step_from_a_random_history():
    """One step with every delay slot, state and input different, per setting."""
    rng = np.random.default_rng(1)
    jx = _jax(MIXED)
    L, B = jx.hist_len, len(MIXED)
    h1, h2 = rng.uniform(0, 300, (L, B)), rng.uniform(0, 400, (L, B))  # row l: the state l steps ago
    u1, p3, v3 = rng.normal(0, 5, B), rng.uniform(20, 80, (3, B)), rng.normal(0, 2, (3, B))
    slot = -np.arange(L) % L
    c = list(jx._carry)
    c[0], c[1], c[2], c[3] = np.empty_like(h1), np.empty_like(h2), h1[0], h2[0]
    c[0][slot], c[1][slot] = h1, h2
    jx._carry = tuple(c)
    x1, x2 = jx.step(u1, p3, v3)
    for i, p in enumerate(MIXED):
        ref = STNGPeRate(p)
        s = -np.arange(ref.hist_len) % ref.hist_len
        ref.h1[s, 0], ref.h2[s, 0] = h1[:ref.hist_len, i], h2[:ref.hist_len, i]
        ref.x1, ref.x2 = h1[0, i:i + 1], h2[0, i:i + 1]
        r1, r2 = ref.step(u1[i], p3[:, i:i + 1], v3[:, i:i + 1])
        np.testing.assert_allclose([x1[i], x2[i]], [r1[0], r2[0]], rtol=0, atol=STEP_TOL, err_msg=f"lane {i}")


@needs_jax
def test_short_run_mixed_settings_noise_and_stimulation():
    """200 ms, every lane its own Params and seed: tone + step + noise + a stimulation waveform."""
    n, B = 2000, len(MIXED)
    seeds = [11, 12, 13, 14, 15, 11]
    u1 = np.random.default_rng(2).normal(0, 3, (n, B))
    p0, u20 = 27.0, U2
    jx = _jax(MIXED, p0=p0, u2_0=u20)
    out = jx.run(n, u1, drive=_drive, noise_sd=(1.0, 1.0), seeds=seeds, chunk_steps=700)
    assert out["x1"].shape == (n, B) and jx.t_ms == pytest.approx(200.0)
    np.testing.assert_allclose(out["u1"], u1, rtol=0, atol=0)
    for i, p in enumerate(MIXED):
        ref, rng = STNGPeRate(p, p0=p0, u2_0=u20), np.random.default_rng(seeds[i])
        x = np.empty((n, 2))
        for k in range(n):
            t = k * p.dt
            pin, u2 = _drive_np(np.array([t, t + 0.5 * p.dt, t + p.dt]))
            n1, n2 = rng.standard_normal(2)
            a, b = ref.step(u1[k, i], (pin + n1)[:, None], (u2 + n2)[:, None])
            x[k] = a[0], b[0]
        np.testing.assert_allclose(np.stack([out["x1"][:, i], out["x2"][:, i]], 1), x, rtol=0, atol=RUN_TOL, err_msg=f"lane {i}")


@needs_jax
def test_control_hook_closes_the_loop():
    """u1 = -k x1, a toy law of ours: the hook sees the state at the step's start, as a loop around
    the reference does, and its state carries on into the next run()."""
    def law(count, x1, x2, k):
        return count + 1, -0.1 * x1

    ps = [Params(u2_sign=-1.0), Params(u2_sign=-1.0, tau1=7.0)]
    jx = _jax(ps)
    a = jx.run(600, p_in=42.0, u2=U2, control=law, control_state=0)
    b = jx.run(400, p_in=42.0, u2=U2, control=law, control_state=jx.control_state)
    assert int(jx.control_state) == 1000
    for i, p in enumerate(ps):
        ref, x, u = STNGPeRate(p), [], []
        for _ in range(1000):
            u.append(-0.1 * ref.x1[0])
            x.append(ref.step(u[-1], 42.0, U2)[0][0])
        np.testing.assert_allclose(np.concatenate([a["x1"], b["x1"]])[:, i], x, rtol=0, atol=RUN_TOL)
        np.testing.assert_allclose(np.concatenate([a["u1"], b["u1"]])[:, i], u, rtol=0, atol=RUN_TOL)


@needs_jax
@pytest.mark.parametrize("rng", ["numpy", "jax"])
def test_lane_chunk_and_record_independence(rng):
    """A lane runs the same alone or beside others, whatever the chunks and the recording interval."""
    kw = dict(drive=_drive, noise_sd=(1.0, 1.0), rng=rng)
    full = _jax(MIXED).run(300, seeds=[1, 2, 3, 4, 5, 6], **kw)
    alone = _jax([MIXED[2]]).run(300, seeds=[3], chunk_steps=100, record_every=10, **kw)
    np.testing.assert_allclose(alone["x1"][:, 0], full["x1"][9::10, 2], rtol=0, atol=RUN_TOL)
    np.testing.assert_allclose(alone["t_ms"], full["t_ms"][9::10])
    jx = _jax([MIXED[2]])   # the noise goes on across run() calls and starts over on reset()
    first = jx.run(100, seeds=[3], **kw)["x1"]
    second = jx.run(200, seeds=[3], **kw)["x1"]
    np.testing.assert_allclose(np.concatenate([first, second])[:, 0], full["x1"][:, 2], rtol=0, atol=RUN_TOL)
    jx.reset()
    np.testing.assert_array_equal(jx.run(100, seeds=[3], **kw)["x1"], first)


def _input_noise(out, p, p_in, u2):
    """The noise each input got at every step, read back from the states: (steps, 2, lanes). While
    the delayed states are still zero, S is constant over a step, so RK4 gives
    x' = (1 - c) x + c S with c below; S then inverts to the input."""
    got = []
    for x, tau, M, B, gain, mean in ((out["x1"], p.tau1, p.M1, p.B1, p.g1, p_in),
                                     (out["x2"], p.tau2, p.M2, p.B2, p.u2_sign * p.g2, u2)):
        h = p.dt / tau
        c = h - h**2 / 2 + h**3 / 6 - h**4 / 24
        prev = np.concatenate([np.zeros((1, x.shape[1])), x[:-1]])
        S = (x - (1 - c) * prev) / c
        got.append(-M / 4 * np.log((M * B / S - B) / (M - B)) / gain - mean)
    return np.stack(got, 1)


@needs_jax
@pytest.mark.parametrize("rng", ["numpy", "jax"])
def test_each_input_gets_its_own_noise(rng):
    """With a different spread per input, each input gets its own, and the two draws are independent
    of each other, between lanes and in time. The NumPy draws come back number for number."""
    p, sd, n, lanes = Params(u2_sign=-1.0), (2.0, 0.25), 38, 400   # 38 steps: before the shortest delay (40)
    out = _jax(p, lanes).run(n, p_in=5.0, u2=0.1, noise_sd=sd, seeds=range(lanes), rng=rng)
    z = _input_noise(out, p, 5.0, 0.1) / np.array(sd)[None, :, None]
    if rng == "numpy":
        want = np.stack([np.random.default_rng(s).standard_normal((n, 2)) for s in range(lanes)], -1)
        np.testing.assert_allclose(z, want, rtol=0, atol=1e-6)
    # 15,200 samples per input: standard errors of about 0.008 (mean, correlations) and 0.006 (spread)
    assert np.abs(z.mean((0, 2))).max() < 0.05
    assert np.abs(z.std((0, 2)) - 1).max() < 0.04
    for a, b in ((z[:, 0], z[:, 1]), (z[1:], z[:-1]), (z[..., 1:], z[..., :-1])):
        assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.05


@needs_jax
def test_float32_same_noise():
    """500 ms in float32 with the reference's noise: within 2e-3 spk/s at every step."""
    n, p, seeds = 5000, Params(u2_sign=-1.0), [31, 32]
    out = _jax(p, 2, dtype="float32").run(n, drive=_drive, noise_sd=(1.0, 1.0), seeds=seeds)
    ref = STNGPeRate(p, lanes=2)
    z = np.stack([np.random.default_rng(s).standard_normal((n, 2)) for s in seeds], -1)
    for k in range(n):
        t = k * p.dt
        pin, u2 = _drive_np(np.array([t, t + 0.5 * p.dt, t + p.dt]))
        x1, x2 = ref.step(0.0, pin[:, None] + z[k, 0], u2[:, None] + z[k, 1])
        np.testing.assert_allclose([out["x1"][k], out["x2"][k]], [x1, x2], rtol=0, atol=2e-3, err_msg=f"step {k}")


@needs_jax
def test_device_keys_do_not_depend_on_how_they_are_built():
    """All seeds in one call give the keys that one call per seed gives (PARITY.md, § Results)."""
    import jax

    seeds = [0, 1, 5063, 2**31]
    np.testing.assert_array_equal(jax.vmap(jax.random.PRNGKey)(np.array(seeds)),
                                  np.stack([np.asarray(jax.random.PRNGKey(s)) for s in seeds]))


@needs_jax
def test_float32_runs_and_bad_input_is_refused():
    out = _jax(lanes=2, dtype="float32").run(50, p_in=27.0, u2=U2)
    assert out["x1"].dtype == np.float32 and np.isfinite(out["x1"]).all()
    for bad in (dict(params=[Params(), Params(dt=0.05)]), dict(params=[Params(d12=6.05)]),
                dict(params=Params(delay_interp="cubic")), dict(params=Params(history="random"))):
        with pytest.raises(ValueError):
            _jax(**bad)
    jx = _jax(lanes=2)
    for kw in (dict(noise_sd=(1, 1)), dict(noise_sd=(1, 1), seeds=[1]), dict(record_every=7),
               dict(p_in=1.0, drive=_drive), dict(u1=np.zeros((9, 2)))):
        with pytest.raises(ValueError):
            jx.run(10, **kw)
