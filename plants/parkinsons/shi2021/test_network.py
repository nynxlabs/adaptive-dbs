"""Tests of the joined network: the compiled integrator against a plain one put together from parts.py and
Appendix A of So et al. (2012), the readings, and the `Plant` contract. None is a result about the model: they
run a few ms from made-up states, and no firing rate is looked at."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.parkinsons.shi2021 import Network, ShiPlant, model, params, parts
from plants.parkinsons.so2012.test_so2012 import ref_gp, ref_stn

POPS = params.POPULATIONS
# So et al. 2012, Table 4, written out again
G = {"stn": 0.15, "gpe": 0.5}
E_REV = {"stn": 0.0, "gpe": -85.0}


def reference(net, steps, *, state, u, i_str_gpe=0.0, g_min=None, hz=None):
    """Euler steps of the whole network in plain numpy, from the pieces in parts.py."""
    v = {p: net.v[q].copy() for q, p in enumerate(POPS)}
    g = {p: net.g[p].copy() for p in POPS}
    s, z = {"stn": net.S[0].copy(), "gpe": net.S[1].copy()}, net.z.copy()
    dt = net.dt
    for k in range(steps):
        def syn(pre, post):
            return parts.synaptic_current(v[post], s[pre], net.wiring[pre, post], g=G[pre], e_rev=E_REV[pre])
        cortex = 0.0 if g_min is None else parts.cortical_current(v["stn"], k * dt, g_min=g_min, freq_hz=hz)
        i = {"stn": parts.input_current("stn", state, from_gpe=syn("gpe", "stn"), from_cortex=cortex),
             "gpe": parts.input_current("gpe", state, from_gpe=syn("gpe", "gpe"), from_stn=syn("stn", "gpe"),
                                        i_str_gpe=i_str_gpe),
             "gpi": parts.input_current("gpi", state, from_gpe=syn("gpe", "gpi"), from_stn=syn("stn", "gpi"))}
        new_v, new_g = {}, {}
        for p in POPS:
            rate = np.array([ref_stn(v[p][c], *g[p][:, c]) if p == "stn" else ref_gp(v[p][c], *g[p][:, c]) for c in range(10)]).T
            new_v[p], new_g[p] = v[p] + dt * (rate[0] + i[p]), g[p] + dt * rate[1:]
        crossed = parts.crosses_threshold(v["stn"], new_v["stn"])
        flag = {"while_above": (v["stn"] > -10).astype(float), "one_step": crossed, "jump": crossed / dt}[u]
        ds, dz = parts.alpha_synapse_rates(s["stn"], z, flag)
        d_gpe = parts.first_order_rate(s["gpe"], v["gpe"], a=2.0, b=0.04, theta_pre=20.0, theta=-57.0, sigma=2.0)
        s, z = {"stn": s["stn"] + dt * ds, "gpe": s["gpe"] + dt * d_gpe}, z + dt * dz
        v, g = new_v, new_g
    return v, g, s, z


def stirred(seed, **kw):
    """A network in a made-up state: voltages on both sides of -10 mV, open synapses, some calcium."""
    net, rng = Network(rng=np.random.default_rng(seed), **kw), np.random.default_rng(seed + 100)
    net.v[:] = rng.uniform(-80, 20, net.v.shape)
    net.v[0, :5] = -10.5 + 0.1 * np.arange(5)                  # some STN cells about to cross
    net.S[:], net.z[:] = rng.uniform(0, 0.5, net.S.shape), rng.uniform(0, 0.05, 10)
    for g in net.g.values():
        g[-1] = rng.uniform(0, 2, 10)
    return net


@pytest.mark.parametrize("u", params.U_READINGS)
@pytest.mark.parametrize("state,kw", [("parkinsonian", {}), ("healthy", {"i_str_gpe": -5.0}),
                                      ("parkinsonian", {"i_str_gpe": -9.0, "g_min": 0.7, "cortex_hz": 60.0})])
def test_network_is_the_parts_put_together(state, u, kw):
    net = stirred(3, state=state, u_reading=u, **kw)
    want = reference(net, 300, state=state, u=u, i_str_gpe=kw.get("i_str_gpe", 0.0), g_min=kw.get("g_min"),
                     hz=kw.get("cortex_hz"))
    out = net.step(300)
    assert len(out["spikes"]["stn"][0]) > 0                    # so the kick is exercised
    for q, p in enumerate(POPS):
        np.testing.assert_allclose(net.v[q], want[0][p], rtol=1e-8)
        np.testing.assert_allclose(net.g[p], want[1][p], rtol=1e-8)
        np.testing.assert_array_equal(out["v"][q][:, -1], net.v[q])
    np.testing.assert_allclose(net.S, [want[2]["stn"], want[2]["gpe"]], rtol=1e-8)
    np.testing.assert_allclose(net.z, want[3], rtol=1e-8)


def test_u_readings_differ_as_the_equation_says():
    lo, hi, dt = np.full(1, -20.0), np.full(1, 0.0), 0.01
    z = {}
    for k, u in enumerate(params.U_READINGS):
        s, zz = np.zeros(1), np.zeros(1)
        model.alpha_step(lo, hi, s, zz, dt, k)                  # the crossing
        at_crossing = zz[0]
        for _ in range(99):
            model.alpha_step(hi, hi, s, zz, dt, k)              # 0.99 ms above threshold
        z[u] = (at_crossing, s[0] * 0.2 + zz[0])                # d/dt of (0.2 S + z) is the kick - 0.2 (0.2 S + z)
    assert z["jump"][0] == 0.0234 and z["one_step"][0] == pytest.approx(0.000234) and z["while_above"][0] == 0
    assert z["while_above"][1] == pytest.approx(0.0234 * (1 - np.exp(-0.2 * 0.99)) / 0.2, rel=2e-3)


def test_jump_peaks_at_0_043():
    s, z, out = np.zeros(1), np.zeros(1), []
    model.alpha_step(np.full(1, -20.0), np.zeros(1), s, z, 0.01, 2)
    for _ in range(2000):
        model.alpha_step(np.full(1, -60.0), np.full(1, -60.0), s, z, 0.01, 2)
        out.append(s[0])
    assert max(out) == pytest.approx(0.0234 * 5 / np.e, rel=2e-3) and np.argmax(out) == pytest.approx(500, abs=3)


def test_defaults():
    d = inspect.signature(Network).parameters
    assert d["u_reading"].default == ShiPlant().config["u_reading"] == "while_above"
    assert params.G_SYN == {"stn_gpe": 0.15, "stn_gpi": 0.15, "gpe_stn": 0.5, "gpe_gpe": 0.5, "gpe_gpi": 0.5}


def test_plant_contract():
    def run(parts_s, seed=4, **config):
        p = ShiPlant({"step_ms": 5.0, **config}, seed)
        assert isinstance(p, Plant)
        first = p.reset()
        assert first.t_end_s == 0 and len(first.values["gpe_v"]) == 0
        out = [p.step(d, StimCommand()) for d in parts_s]
        return p, np.concatenate([o.observation.values["gpe_v"] for o in out]), out
    p, a, out = run([0.03])
    _, b, _ = run([0.005, 0.02, 0.005])
    np.testing.assert_array_equal(a, b)
    assert a.shape == (300,) and p.voltages("gpe").shape == (10, 300) and len(p.spike_times("stn")) == 10
    np.testing.assert_array_equal(p.voltages("gpe").mean(axis=0), a)
    counted = sum(len(t) for t in p.spike_times("gpi")) / 10 / 0.005
    assert out[0].observation.values["gpi_rate"].sum() == pytest.approx(counted)
    assert len(out[0].pulses) == 0 and not out[0].stim.on
    assert not np.array_equal(a, run([0.03], seed=5)[1])
    p.reset()
    np.testing.assert_array_equal(p.step(0.03, StimCommand()).observation.values["gpe_v"], a)


def test_seed_pairs_inputs():
    a, b = ShiPlant({"i_str_gpe": -16.0}, 7), ShiPlant({"g_min": 0.8, "cortex_hz": 25.0, "u_reading": "jump"}, 7)
    a.reset(), b.reset()
    np.testing.assert_array_equal(a.net.v, b.net.v)
    np.testing.assert_array_equal(a.net.pre, b.net.pre)
    c = ShiPlant({}, 8)
    c.reset()
    assert not np.array_equal(a.net.pre, c.net.pre)


def test_no_stimulation_and_refusals():
    p = ShiPlant()
    p.reset()
    assert not p.capabilities.stim.accepts()
    for cmd in (StimCommand(on=True), StimCommand(frequency_hz=130.0), StimCommand(amplitude=300.0)):
        with pytest.raises(StimCommandError):
            p.step(0.1, cmd)
    with pytest.raises(ValueError):
        p.step(0.03, StimCommand())
    for bad in ({"nonsense": 1}, {"state": "pd"}, {"u_reading": "impulse"}, {"i_str_gpe": 3.0},
                {"g_min": 0.8}, {"cortex_hz": 25.0}, {"step_ms": 0.5}):
        with pytest.raises(ValueError):
            ShiPlant(bad)
