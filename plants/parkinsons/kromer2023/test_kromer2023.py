"""Tests for the Kromer 2023 plant: the equations against a plain restatement, the wiring rules, the pieces
the paper prints exactly, and the `Plant` contract. None of them is a result about the model."""
from __future__ import annotations

import math

import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError, StimParam
from plants.parkinsons.kromer2023 import KromerPlant, Network, build_wiring
from plants.parkinsons.kromer2023 import model as M
from plants.parkinsons.kromer2023.controlled import two_site
from plants.parkinsons.kromer2023.params import DELAY, G, GPE, N_CELLS, STN


def rng(s=0):
    return np.random.default_rng(s)


def network(kind="N", n=3, seed=0, **kw):
    return Network(build_wiring(kind, n, rng(seed)), n, rng(seed + 1), rng(seed + 2), **kw)


# ---------------------------------------------------------------- equations

@pytest.mark.parametrize("u2_off", [False, True])
def test_stn_step_is_equation_2(u2_off):
    r, n, dt = rng(1), 200, 0.05
    v, u1, u2 = r.uniform(-80, 14, n), r.uniform(-50, 50, n), r.uniform(-80, 5, n)
    v[:20] = 15.3
    I, C, z = r.uniform(-50, 200, n), r.uniform(18, 28, n), r.standard_normal(n)
    I[:20] = 5000.0                                            # the first 20 cells must spike
    w, want = 0.0 if u2_off else 0.1, []
    for x, a, b, i, c, e in zip(v, u1, u2, I, C, z):
        x1 = x + dt * (0.439 * (x + 56.2) * (x + 41.4) - a - w * b + i) / c + math.sqrt(2 * 0.5 * dt) * e
        a1 = a + dt * 0.021 * (4.0 * (x + 56.2) - a)
        b1 = b + dt * 0.123 * ((0.015 * (x + 60.0) if x <= -60.0 else 0.0) - b)
        push = 0.0 if u2_off else b1 / (0.1 * abs(b1) + 10.0)
        hit = x1 > 15.4 + push
        want.append((-47.7 - push, a1 + 17.1, b1 - 68.4, True) if hit else (x1, a1, b1, False))
    fired = M.stn_step(v, u1, u2, I, C, dt, z, M.stn_params(u2_off))
    np.testing.assert_allclose(np.array([v, u1, u2, fired]).T, np.array(want, dtype=float), rtol=1e-12, atol=1e-12)
    assert fired[:20].all() and not fired.all()


def test_gpe_step_is_equation_1():
    r, n, dt = rng(2), 200, 0.05
    v, u1 = r.uniform(-90, 24, n), r.uniform(-50, 50, n)
    v[:20], I = 24.9, r.uniform(-50, 200, n)
    I[:20] = 5000.0
    C, z, want = r.uniform(50, 80, n), r.standard_normal(n), []
    for x, a, i, c, e in zip(v, u1, I, C, z):
        x1 = x + dt * (0.943 * (x + 53) * (x + 44) - a + i) / c + math.sqrt(2 * 3.0 * dt) * e
        a1 = a + dt * 0.0045 * (3.895 * (x + 53) - a)
        want.append((-58.36, a1 + 0.353, True) if x1 > 25.0 else (x1, a1, False))
    fired = M.gpe_step(v, u1, I, C, dt, z, M.gpe_params())
    np.testing.assert_allclose(np.array([v, u1, fired]).T, np.array(want, dtype=float), rtol=1e-12, atol=1e-12)
    assert fired[:20].all()


def test_stimulus_profile_is_equation_10():
    s = np.array([0.0, 0.05 / math.pi, 0.1])
    np.testing.assert_allclose(M.stim_profile(s, 0.0), [1.0, 0.5, 1 / (1 + (2 * math.pi) ** 2)])


def test_striatal_response_is_equation_12():
    r = 0.67e-3
    f = lambda t, lit=False: M.msn_rate(float(t), lit, r)  # noqa: E731
    assert f(-1) == r and f(2.1) == 0.145 and f(4.3) == 0 and f(104.1) == 0 and f(304.3) == r
    assert f(2.8) == pytest.approx(0.145 * math.exp(-0.5))
    assert f(204.2, True) == pytest.approx(104.2 / 200)         # the option: a rate per ms
    assert f(204.2) == pytest.approx(r * 104.2 / 200)           # our choice: back to baseline


# ---------------------------------------------------------------- one spike through each synapse

def _quiet(net):
    """No noise, no background spikes, cells held where they are by a huge capacitance."""
    net.C = {p: np.full_like(c, 1e12) for p, c in net.C.items()}
    return net


@pytest.mark.parametrize("path", ["ctx_stn", "msn_gpe", "stn_gpe", "gpe_gpe", "gpe_stn"])
def test_a_spike_arrives_once_at_its_targets_after_its_delay(path):
    """Put one spike of cell 0 in the pathway's buffer as the integrator does, and watch the conductances."""
    net = _quiet(network())
    pre, post = path.split("_")
    order = ("ctx_stn", "msn_gpe", "stn_gpe", "gpe_gpe", "gpe_stn")
    buf, d = net._bufs[order.index(path)], round(DELAY[path] / net.dt)
    hits = net.wiring.targets[path][0]
    M._send(buf, d, net.wiring.targets[path], 0)
    net._p = (net._p[0][:-1] + (0.0,), net._p[1][:-1] + (0.0,))                     # no noise
    row = {"ctx_stn": 0, "gpe_stn": 3, "stn_gpe": 0, "gpe_gpe": 3, "msn_gpe": 4}[path]
    cond = net.g_stn if post == "stn" else net.g_gpe
    # silence the generators for this check
    import plants.parkinsons.kromer2023.model as mod
    saved = mod.R_CTX_HZ, mod.R_MSN_HZ
    mod.R_CTX_HZ = mod.R_MSN_HZ = 0.0
    try:
        net.run(d * net.dt)
        assert cond[row].sum() == 0
        net.run(net.dt)
    finally:
        mod.R_CTX_HZ, mod.R_MSN_HZ = saved
    assert set(np.flatnonzero(cond[row])) == set(hits)
    tau = {"ctx_stn": 2, "stn_gpe": 2, "gpe_gpe": 5, "msn_gpe": 5, "gpe_stn": 8}[path]
    np.testing.assert_allclose(cond[row][hits], 0.85 * G[3][path] * (1 - 0.05 / tau))
    if path in ("ctx_stn", "stn_gpe"):
        share = {"ctx_stn": 0.6, "stn_gpe": 0.36}[path]
        np.testing.assert_allclose(cond[1][hits], share * 0.85 * G[3][path] * (1 - 0.05 / 100))
        np.testing.assert_allclose(cond[2][hits], share * 0.85 * G[3][path] * (1 - 0.05 / 2))


def test_a_pulse_fires_the_cortex_then_the_striatum():
    """At a pulse the site's cell always fires; its striatal partner answers 10.5 ms later, with the area
    under Eq. 12's first branch (about 0.25 spikes) on average."""
    got, early, area = 0, 0, 0.145 * 0.7 * math.sqrt(2 * math.pi) * math.erf(3 / math.sqrt(2))
    net = network()
    p = np.ones(N_CELLS["ctx"])
    for _ in range(3):
        out = net.run(400.0, [(50.0, p)])
        t0 = net.t_ms - 350.0
        t, i = out["ctx"]
        assert set(i[np.abs(t - t0) < 1e-6]) == set(range(1000))
        t = out["msn"][0] - t0
        got += ((t > 10.5) & (t <= 14.75)).sum() / 1000 / 3
        early += ((t >= 0) & (t <= 10.5)).sum()
        assert ((t > 14.8) & (t < 114.6)).sum() == 0
    assert got == pytest.approx(area, abs=0.03)
    assert early < 60                                           # baseline: 0.67 Hz x 1000 cells x 10.5 ms x 3 = 21


def test_generators_fire_at_their_printed_rates():
    out = network().run(4000.0)
    assert len(out["ctx"][0]) / 4000 == pytest.approx(4.0, abs=0.13)             # 1000 cells: Hz = spikes/ms
    assert len(out["msn"][0]) / 4000 == pytest.approx(0.67, abs=0.055)


def test_poisson_stand_ins():
    out = network(poisson={"stn": 11.8, "gpe": 30.4}).run(4000.0)
    assert len(out["stn"][0]) / 100 / 4 == pytest.approx(11.8, rel=0.06)
    assert len(out["gpe"][0]) / 300 / 4 == pytest.approx(30.4, rel=0.03)


# ---------------------------------------------------------------- wiring

@pytest.mark.parametrize("kind", ["N", "D", "S"])
@pytest.mark.parametrize("n", [3, 30])
def test_every_cell_sends_its_printed_number_of_connections(kind, n):
    w = build_wiring(kind, n, rng(3))
    for path, m in {"ctx_stn": 3, "msn_gpe": 10, "gpe_stn": 1, "gpe_gpe": 20, "stn_gpe": n}.items():
        t = w.targets[path]
        assert t.shape[1] == m and all(len(set(row)) == m for row in t)
    assert not (w.targets["gpe_gpe"] == np.arange(300)[:, None]).any()
    np.testing.assert_array_equal(w.ctx_msn, np.arange(1000))


def test_n_network_takes_the_nearest_cells():
    w = build_wiring("N", 3, rng(4))
    for i in (0, 17, 50, 99):
        d = np.abs(w.s["gpe"] - w.s["stn"][i])
        assert set(w.targets["stn_gpe"][i]) == set(np.argsort(d)[:3])


def test_d_network_moves_a_tenth_by_d():
    n, d = build_wiring("N", 3, rng(5)), build_wiring("D", 3, rng(5))
    for path, (pre, post) in {"ctx_stn": ("ctx", "stn"), "gpe_gpe": ("gpe", "gpe"), "stn_gpe": ("stn", "gpe")}.items():
        moved = np.array([[x not in row for x in new] for new, row in zip(d.targets[path], n.targets[path])])
        assert moved.mean() == pytest.approx(0.1, abs=0.02)
        i, j = np.nonzero(moved)
        inside = d.s[pre][i] < 0.3
        shift = d.s[post][d.targets[path][i, j]] - d.s[pre][i]
        assert np.abs(shift[inside] - 0.15).max() < 0.03


def test_s_network_skips_every_second_cell():
    w = build_wiring("S", 3, rng(6))
    t = np.sort(w.targets["stn_gpe"][20:80], axis=1)
    assert (np.diff(t, axis=1) == 2).all()
    n = build_wiring("N", 3, rng(6))
    np.testing.assert_array_equal(w.targets["gpe_stn"], n.targets["gpe_stn"])      # one connection: nothing to skip


def test_cut_removes_only_the_named_input():
    w = build_wiring("N", 3, rng(7))
    cells = w.center("stn", 3)
    c = w.cut("gpe_stn", cells)
    assert (c.in_degree("gpe_stn")[cells] == 0).all() and (w.in_degree("gpe_stn")[cells] > 0).all()
    assert c.in_degree("gpe_stn").sum() + w.in_degree("gpe_stn")[cells].sum() == 300
    np.testing.assert_array_equal(c.targets["ctx_stn"], w.targets["ctx_stn"])


# ---------------------------------------------------------------- the plant

def test_plant_contract_and_repeatability():
    a, b = KromerPlant({"network": "D"}, seed=3), KromerPlant({"network": "D"}, seed=3)
    assert isinstance(a, Plant)
    cmd = StimCommand(on=True, frequency_hz=10.0)
    ra, rb = [], []
    for p, r in ((a, ra), (b, rb)):
        p.reset()
        r += [p.step(0.05, cmd) for _ in range(6)]
    for x, y in zip(ra, rb):
        for n in ("stn_rate", "gpe_rate"):
            assert len(x.observation.values[n]) == 50
            np.testing.assert_array_equal(x.observation.values[n], y.observation.values[n])
    a.reset()
    np.testing.assert_array_equal(a.step(0.05, cmd).observation.values["gpe_rate"], ra[0].observation.values["gpe_rate"])


def test_step_length_does_not_change_the_run():
    out = []
    for sizes in ([0.3], [0.1, 0.007, 0.193]):
        p = KromerPlant({"sites": two_site(0.1, 20.0)}, seed=4)
        p.reset()
        r = [p.step(s, StimCommand(on=True, frequency_hz=7.0)) for s in sizes]
        out.append((np.concatenate([x.observation.values["gpe_rate"] for x in r]),
                    np.concatenate([x.pulses.times_s for x in r])))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    np.testing.assert_allclose(out[0][1], out[1][1])
    np.testing.assert_allclose(out[0][1], [0, 0.02, 1 / 7, 1 / 7 + 0.02, 2 / 7])      # the last test pulse is still due


def test_a_new_rate_keeps_the_phase_of_the_train():
    """A controller that nudges the rate every step gets pulses at that rate, not one per step."""
    p = KromerPlant(seed=5)
    p.reset()
    t = np.concatenate([p.step(0.01, StimCommand(on=True, frequency_hz=5.0 - 0.01 * (k % 2))).pulses.times_s for k in range(100)])
    assert len(t) == 5 and t[0] == 0
    np.testing.assert_allclose(np.diff(t), 0.2, atol=1e-3)
    p.step(0.01, StimCommand(on=False))
    np.testing.assert_allclose(p.step(0.01, StimCommand(on=True)).pulses.times_s, [1.01])       # switched on: a pulse at once


def test_plant_takes_only_pulse_rate_and_on_off():
    p = KromerPlant()
    p.reset()
    assert p.capabilities.stim.accepts() == {StimParam.FREQUENCY, StimParam.ON}
    with pytest.raises(StimCommandError):
        p.step(0.01, StimCommand(amplitude=2.0))
    with pytest.raises(ValueError):
        KromerPlant({"nope": 1})
    with pytest.raises(ValueError):
        KromerPlant({"n_stn_gpe": 10}).reset()                  # Table 3 has conductances for 3 and 30


def test_same_network_different_trials():
    a, b = (KromerPlant({"network": "D", "network_seed": 1}, seed=s) for s in (1, 2))
    a.reset(), b.reset()
    np.testing.assert_array_equal(a.net.C["stn"], b.net.C["stn"])
    np.testing.assert_array_equal(a.wiring.targets["stn_gpe"], b.wiring.targets["stn_gpe"])
    assert not np.array_equal(a.net.stn[0], b.net.stn[0])


def test_table_1_signs():
    assert STN["d2"] < 0 < GPE["d"] and STN["vr2"] < STN["vr"] < STN["vt"]
