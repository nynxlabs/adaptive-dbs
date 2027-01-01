"""Tests for the So 2012 plant: the equations against a second writing of them, synapses, inputs and scoring,
and the `Plant` contract. They check our code, not the paper's results."""
from __future__ import annotations

import math

import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.parkinsons.so2012 import Network, SoPlant, single_cell
from plants.parkinsons.so2012 import model as M
from plants.parkinsons.so2012.controlled import SmcInput, count_errors, pick
from plants.parkinsons.so2012.params import ALPHA

E = math.exp
SMALL = {"n_cells": 10, "step_ms": 50.0}


# ---------------------------------------------------------------- Appendix A, written out a second time

def ref_stn(v, h, n, r, c, ca):
    s = lambda x: 1 / (1 + E(-x))  # noqa: E731
    b = 1 / (1 + E(-(r - 0.4) / 0.1)) - 1 / (1 + E(4))
    i_t = 0.5 * s((v + 63) / 7.8) ** 3 * b ** 2 * r * (v - 0)
    i_ca = 2 * c ** 2 * (v - 140)
    i = (2.25 * (v + 60) + 37 * s((v + 30) / 15) ** 3 * h * (v - 55) + 45 * n ** 4 * (v + 80) + i_t + i_ca
         + 20 * (v + 80) * ca / (ca + 15))
    return [-i, 0.75 * (1 / (1 + E((v + 39) / 3.1)) - h) / (1 + 500 / (1 + E(-(v + 57) / -3))),
            0.75 * (s((v + 32) / 8) - n) / (1 + 100 / (1 + E(-(v + 80) / -26))),
            0.2 * (1 / (1 + E((v + 67) / 2)) - r) / (7.1 + 17.5 / (1 + E(-(v + 68) / -2.2))),
            0.08 * (s((v + 20) / 8) - c) / (1 + 10 / (1 + E((v + 80) / 26))),
            3.75e-5 * (-i_ca - i_t - 22.5 * ca)]


def ref_gp(v, h, n, r, ca):
    s = lambda x: 1 / (1 + E(-x))  # noqa: E731
    i_t = 0.5 * s((v + 57) / 2) ** 3 * r * v
    i_ca = 0.15 * s((v + 35) / 2) ** 3 * (v - 120)
    i = (0.1 * (v + 65) + 120 * s((v + 37) / 10) ** 3 * h * (v - 55) + 30 * n ** 4 * (v + 80) + i_t + i_ca
         + 10 * (v + 80) * ca / (ca + 10))
    tau = 0.05 + 0.27 / (1 + E(-(v + 40) / -12))
    return [-i, 0.75 * (1 / (1 + E((v + 58) / 12)) - h) / tau, 0.75 * (s((v + 50) / 14) - n) / tau,
            0.2 * (1 / (1 + E((v + 70) / 2)) - r) / 30, 1e-4 * (-i_ca - i_t - 15 * ca)]


def ref_th(v, h, r, power):
    i = (0.05 * (v + 70) + 3 * (1 / (1 + E(-(v + 37) / 7))) ** 3 * h * (v - 50)
         + 5 * (0.75 * (1 - h)) ** power * (v + 75) + 5 * (1 / (1 + E(-(v + 60) / 6.2))) ** 2 * r * v)
    tau_h = 1 / (0.128 * E(-(v + 46) / 18) + 4 / (1 + E(-(v + 23) / 5)))
    return [-i, (1 / (1 + E((v + 41) / 4)) - h) / tau_h, (1 / (1 + E((v + 84) / 4)) - r) / (0.15 * (28 + E(-(v + 25) / 10.5)))]


@pytest.mark.parametrize("pop,power", [("stn", 0), ("gp", 0), ("th", 1), ("th", 4)])
def test_one_euler_step_is_appendix_a(pop, power):
    rng = np.random.default_rng(1)
    n, dt = 40, 0.01
    v = rng.uniform(-95, 40, n)
    rows = {"stn": 5, "gp": 4, "th": 2}[pop]
    g = rng.uniform(0.05, 0.95, (rows, n))
    if pop != "th":
        g[-1] *= 20                      # calcium isn't a fraction
    current, w = rng.uniform(-20, 40, n), np.empty((11, n))
    ref = {"stn": ref_stn, "gp": ref_gp, "th": lambda *x: ref_th(*x, power)}[pop]
    want = np.array([[x + dt * dx for x, dx in zip(row, ref(*row))] for row in np.vstack([v, g]).T]).T
    want[0] += dt * current
    if pop == "th":
        M.th_step(v, g, dt, current, w, power == 4)
    else:
        {"stn": M.stn_step, "gp": M.gp_step}[pop](v, g, dt, current, w)
    np.testing.assert_allclose(np.vstack([v, g]), want, rtol=1e-11)


def test_exp_matches_numpy():
    x = np.linspace(-690, 690, 20001)
    out = np.empty_like(x)
    M._expo(x, 0.0, 1.0, out)
    np.testing.assert_allclose(out, np.exp(x), rtol=2e-13)


# ---------------------------------------------------------------- synapses and wiring

def test_alpha_synapse_is_table_6():
    """z' = 0.234 u - 0.4 z - 0.04 S is critically damped: one spike gives S = 0.234 t exp(-t / 5)."""
    dt, s, z = 0.001, np.zeros(1), np.zeros(1)
    lo, hi = np.full(1, -20.0), np.full(1, 0.0)
    M._alpha(lo, hi, s, z, dt, 0)
    got = []
    for _ in range(20000):
        M._alpha(hi, hi, s, z, dt, 0)                # staying above threshold adds nothing
        got.append(s[0])
    t = dt * np.arange(1, 20001)
    np.testing.assert_allclose(got, ALPHA["kick"] * t * np.exp(-t / 5), atol=2e-4)


def test_kick_options():
    out = []
    for kick in range(3):
        s, z = np.zeros(1), np.zeros(1)
        M._alpha(np.full(1, -20.0), np.zeros(1), s, z, 0.01, kick)
        M._alpha(np.zeros(1), np.zeros(1), s, z, 0.01, kick)
        out.append(z[0])
    assert out[0] == pytest.approx(0.234 * (1 - 0.004))
    assert out[1] == pytest.approx(0.01 * out[0])
    assert out[2] == pytest.approx(0.00234)


@pytest.mark.parametrize("kind", M.WIRINGS)
def test_every_cell_has_two_inputs_and_two_targets(kind):
    pre = M.wiring(kind, 12, np.random.default_rng(0))
    for q in range(5):
        assert (pre[q, :, 0] != pre[q, :, 1]).all()
        assert (np.bincount(pre[q].ravel(), minlength=12) == 2).all()
    assert (pre[3] != np.arange(12)[:, None]).all()          # no GPe cell onto itself


def test_each_synapse_is_table_4():
    """One 0.01 ms step from S = 1 in one population moves each target by -dt * inputs * g (v - E), so STN
    excites and GPe and GPi inhibit."""
    def nets():
        return (Network("pd", np.random.default_rng(3), n=10, record_ms=0.01) for _ in range(2))
    pathways = {("stn", "gpe"): (2, 0.15, 0.0), ("stn", "gpi"): (2, 0.15, 0.0), ("gpe", "stn"): (2, 0.5, -85.0),
                ("gpe", "gpe"): (2, 0.5, -85.0), ("gpe", "gpi"): (2, 0.5, -85.0), ("gpi", "th"): (1, 0.17, -85.0)}
    for q, source in enumerate(("stn", "gpe", "gpi")):
        a, b = nets()
        b.S[q] = 1.0
        start = {p: v.copy() for p, v in a.v.items()}
        a.step(np.zeros(1)), b.step(np.zeros(1))
        for target in ("stn", "gpe", "gpi", "th"):
            inputs, g, e = pathways.get((source, target), (0, 0.0, 0.0))
            want = -0.01 * inputs * g * (start[target] - e)
            np.testing.assert_allclose(b.v[target] - a.v[target], want, atol=1e-12)
            assert not inputs or (want > 0).all() == (source == "stn")


# ---------------------------------------------------------------- pulses

def test_one_dbs_pulse_makes_one_spike_per_cell():
    """The pulse of §2.1 on an unconnected, silent GP cell."""
    current = np.zeros((1, 6000))
    current[0, 3000:3030] = 300.0
    v = single_cell("gp", current)[0]
    assert np.sum((v[3000:-1] < -10) & (v[3001:] >= -10)) == 1


def test_smc_input():
    s = SmcInput(np.random.default_rng(5))
    on = s.until(200_000.0)
    f = 1000.0 / np.diff(on)
    assert f.mean() == pytest.approx(14.0, rel=0.02)
    assert f.std() / f.mean() == pytest.approx(0.2, abs=0.02)
    t = np.arange(0, 2000, 0.01)
    i = SmcInput(np.random.default_rng(5)).current(t)
    k = np.sum(on < 1990)
    assert set(np.unique(i)) == {0.0, 3.5}
    assert np.sum(i[:199000] > 0) * 0.01 == pytest.approx(5.0 * k, abs=5.0)


# ---------------------------------------------------------------- scoring

def test_error_counting():
    on = np.array([100.0, 200.0, 300.0])
    t = np.array([105.0, 210.0, 215.0, 224.9, 260.0, 262.0, 325.0])       # cell 0 only
    e = count_errors((t, np.zeros(7, dtype=int)), on, 2)
    # cell 0: hit, burst, miss (325 is outside the window), strays 260, 262, 325; cell 1: three misses
    assert (e["miss"], e["burst"], e["spurious"], e["spurious_runs"], e["inputs"]) == (4, 1, 3, 2, 3)


def test_plant_signals_add_up_to_the_error_index():
    p = SoPlant(SMALL, seed=2)
    p.reset()
    r = p.step(1.5, StimCommand())
    on = p.onsets()
    on_scored = on[on <= 1475.0]
    th = tuple(np.concatenate([s["th"][j] for s in p.spikes]) for j in (0, 1))
    e = count_errors(th, on_scored, 10)
    strays = count_errors(th, on, 10, 0.0, 1475.0)["spurious"]
    v = r.observation.values
    assert v["smc_inputs"].sum() == len(on_scored) > 0
    assert v["th_errors"].sum() * 10 == pytest.approx(e["miss"] + e["burst"] + strays)


# ---------------------------------------------------------------- the Plant contract

def test_same_seed_same_run_however_it_is_stepped():
    def run(parts, seed=4):
        p = SoPlant(SMALL | {"targets": {"stn": 0.5, "gpi": 0.2}}, seed)
        assert isinstance(p, Plant)
        p.reset()
        out = [p.step(d, StimCommand(on=True)) for d in parts]
        return p, np.concatenate([o.observation.values["gpi_syn"] for o in out]), np.concatenate([o.pulses.times_s for o in out])
    p1, a, ta = run([0.3])
    p2, b, tb = run([0.05, 0.15, 0.1])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(ta, tb)
    assert len(ta) == 39 and np.allclose(np.diff(ta), 1 / 130, atol=1.1e-5)
    assert not np.array_equal(a, run([0.3], seed=5)[1])
    p1.reset()
    np.testing.assert_array_equal(p1.step(0.3, StimCommand(on=True)).observation.values["gpi_syn"], a)


def test_pulses_carry_over_a_step_boundary():
    p = SoPlant(SMALL)
    p.reset()
    stim = p.capabilities.initial_stim.apply(StimCommand(on=True, frequency_hz=130.0))
    whole = p._current(stim, 100_000, 0.01)[0]
    p.reset()
    parts = []
    for m in (30_010, 777, 69_213):                    # 30_010 cuts nothing special; 777 lands inside a period
        parts.append(p._current(stim, m, 0.01)[0])
        p.net.k += m
    np.testing.assert_array_equal(np.concatenate(parts), whole)
    assert whole.sum() == 130 * 30 * 300.0
    p.reset()                                          # cut one pulse in half, then ask for a smaller amplitude
    a = p._current(stim, 10, 0.01)[0]
    p.net.k += 10
    b = p._current(stim.apply(StimCommand(amplitude=100.0)), 1000, 0.01)[0]
    assert (a == 300).all() and (b[:20] == 300).all() and b[20] == 0 and b[770 - 10] == 100


def test_seed_pairs_conditions():
    """Stimulation and lesions change neither the start nor the sensorimotor input."""
    a, b = SoPlant(SMALL, 7), SoPlant(SMALL | {"lesion": {"gpi": 0.3}, "targets": {"gpi": 1.0}}, 7)
    a.reset(), b.reset()
    np.testing.assert_array_equal(a.net.v["stn"], b.net.v["stn"])
    a.step(0.5, StimCommand()), b.step(0.5, StimCommand(on=True))
    np.testing.assert_array_equal(a.onsets(), b.onsets())
    np.testing.assert_array_equal(a.net.v["stn"], b.net.v["stn"])       # GPi feeds nothing back (§4.1)


def test_shares_nest_and_are_checked():
    lo, hi = (pick({"stn": x}, 100, np.random.default_rng(1))["stn"] for x in (0.28, 0.38))
    assert len(lo) == 28 and len(hi) == 38 and set(lo) < set(hi)
    with pytest.raises(ValueError):
        SoPlant({"targets": {"th": 0.5}})
    with pytest.raises(ValueError):
        SoPlant({"lesion": {"stn": 1.5}})


def test_lesioned_cells_are_silent():
    p = SoPlant(SMALL | {"lesion": {"gpi": 1.0, "gpe": 0.5}}, 1)
    p.reset()
    r = p.step(0.3, StimCommand())
    assert (r.observation.values["gpi_syn"] == 0).all() and (r.observation.values["gpi_rate"] == 0).all()
    fired = np.unique(np.concatenate([s["gpe"][1] for s in p.spikes]))
    assert not set(fired) & set(p.lesioned["gpe"])


def test_lead_in_keeps_the_clock_and_refusals():
    p = SoPlant(SMALL | {"lead_in_ms": 100.0}, 1)
    o = p.reset()
    assert o.t_end_s == 0 and len(o.values["stn_rate"]) == 0
    r = p.step(0.2, StimCommand(on=True))
    assert r.observation.t_end_s == pytest.approx(0.2) and r.pulses.times_s[0] == 0
    assert all((s["gpi"][0] >= 0).all() for s in p.spikes)
    with pytest.raises(StimCommandError):
        p.step(0.05, StimCommand(amplitude=1e4))
    with pytest.raises(ValueError):
        p.step(0.03, StimCommand())
    with pytest.raises(ValueError):
        SoPlant({"nonsense": 1})


def test_panel_runners_run():
    """Wiring only: tiny networks and a tenth of the run length."""
    from adapters import so2012_panels as P
    cfg = {"n_cells": 10, "n_sims": 2, "run_s": 0.5, "workers": 2}
    out = P.network(cfg, 0)
    f = dict(zip(out["features"]["x"], out["features"]["y"]))
    assert {"pd_ei", "healthy_gpi_rate", "dbs130_ei_runs"} <= set(f)
    assert f["pd_ei"] == pytest.approx(f["pd_miss"] + f["pd_burst"] + f["pd_spurious"])
    assert f["pd_ei_runs"] <= f["pd_ei"]
    P.frequency({**cfg, "n_sims": 1, "freqs_hz": [40, 100, 130]}, 0)
    P.stn_dbs({**cfg, "n_sims": 1}, 0), P.gpi_dbs({**cfg, "n_sims": 1}, 0)
    g = P.grid({**cfg, "n_sims": 1, "target": "stn", "mode": "lesion", "levels": [0, 100]}, 0)
    assert len(g["ei_by_total"]["x"]) == 4
    c = P.cells({"settle_ms": 20, "count_ms": 50, "stn_amps": [10], "gp_amps": [5, 10, 20], "th_amps": [2, 4, 8]}, 0)
    assert "stn_fi" in c
    with pytest.raises(ValueError):
        P.network({**cfg, "nonsense": 1}, 0)


def test_rank_corr():
    from adapters.so2012_panels import rank_corr
    assert rank_corr([1, 2, 3], [2, 4, 9]) == pytest.approx(1)
    assert rank_corr([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
    assert rank_corr([1, 1, 2, 2], [1, 2, 3, 4]) == pytest.approx(2 / math.sqrt(5))
