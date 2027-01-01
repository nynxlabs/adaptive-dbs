"""Tests of the parts. Values passed for constants we didn't find are made up: round numbers, not estimates."""
import inspect

import numpy as np
import pytest

from plants.parkinsons.hahn2010 import CellSettings, InputIntervals, params, parts

MADE_UP_CELL = CellSettings(e_na=1.0, e_k=-1.0, e_ca=2.0, e_leak=-2.0, cm=1.0, area=100.0)
MADE_UP_INTERVALS = InputIntervals(background_sd=1.0, active_mean=5.0, active_sd=0.5)


def test_constants_we_did_not_find_have_no_defaults():
    for cls in (CellSettings, InputIntervals):
        with pytest.raises(TypeError):
            cls()
        assert all(p.default is inspect.Parameter.empty for p in inspect.signature(cls).parameters.values())
    with pytest.raises(TypeError):
        parts.synapse_trace([1.0], [1.0], g_max=1.0)


@pytest.mark.parametrize("cell", [params.STN, params.PALLIDAL])
def test_gates(cell):
    v = np.linspace(-100, 40, 281)
    assert set(cell.gates) == {g for c in cell.currents.values() for g in c.powers}
    for gate in cell.gates.values():
        assert parts.steady(gate, gate.steady[0]) == pytest.approx(0.5)
        t = parts.tau(gate, v)
        assert np.all(np.isfinite(t)) and np.all(t > 0)
    # activation rises with voltage, inactivation falls
    for name, sign in dict(m=1, h=-1, n=1, p=1, q=-1).items():
        assert np.all(sign * np.diff(parts.steady(cell.gates[name], v)) > 0)
    assert parts.steady(cell.gates["r"], 1e-3) > 0.99       # calcium opens it


def test_time_constants_by_hand():
    stn, pallidal = params.STN.gates, params.PALLIDAL.gates
    assert parts.tau(stn["h"], -50.0) == pytest.approx(24.5 / 2 + 1)
    assert parts.tau(pallidal["n"], -40.0) == pytest.approx(2.4 / 2 + 1)
    assert parts.tau(stn["m"], -53.0) == pytest.approx(0.2 + 1.5)
    assert parts.tau(stn["d2"], -60.0) == 130.0
    assert parts.tau(stn["p"], -27.0) == pytest.approx(5 + 0.33 / 2 + np.exp(-5.0))


def test_currents():
    i = parts.ionic_currents(params.STN, 0.0, dict.fromkeys(params.STN.gates, 1.0), MADE_UP_CELL)
    assert i == pytest.approx(dict(na=-49e-3, kdr=57e-3, ahp=0.7e-3, a=5e-3, t=-10e-3, l=-30e-3, leak=0.58e-3))
    half = parts.ionic_currents(params.STN, 0.0, dict.fromkeys(params.STN.gates, 0.5), MADE_UP_CELL)
    powers = dict(na=4, kdr=4, ahp=2, a=3, t=3, l=4, leak=0)   # every gate at a half: 1/2 to the sum of the powers
    assert half == pytest.approx({k: i[k] * 0.5 ** powers[k] for k in i})
    gp = parts.ionic_currents(params.PALLIDAL, 0.0, dict.fromkeys(params.PALLIDAL.gates, 1.0), MADE_UP_CELL)
    assert gp == pytest.approx(dict(na=-40e-3, kdr=4.2e-3, ahp=0.1e-3, t=-13.4e-5, leak=8e-5))


def test_membrane_equation():
    v, cai, stn = -60.0, 1e-4, params.STN
    gates = parts.steady_gates(stn, v, cai)
    base, dca, dg = parts.cell_derivatives(stn, v, cai, gates, 0.0, 0.0, MADE_UP_CELL)
    assert all(x == pytest.approx(0) for x in dg.values())
    i = parts.ionic_currents(stn, v, gates, MADE_UP_CELL)
    assert dca == pytest.approx(parts.dcai_dt(i["t"] + i["l"], cai))
    # 1 nA into 100 um^2 is 1 mA/cm^2, which moves 1 uF/cm^2 by 1000 mV/ms
    up = parts.cell_derivatives(stn, v, cai, gates, 0.0, 1.0, MADE_UP_CELL)[0]
    down = parts.cell_derivatives(stn, v, cai, gates, 1.0, 0.0, MADE_UP_CELL)[0]
    assert up - base == pytest.approx(1000.0) and down - base == pytest.approx(-1000.0)


def test_calcium():
    assert parts.dcai_dt(0.0, 1.0) == pytest.approx(-0.2)
    assert parts.dcai_dt(-1.0, 0.0) > 0          # inward current raises it


def test_synapse_matches_its_equation():
    a, b, events = 2.0, 0.1, [1.0, 1.2, 6.0]     # the second event lands inside the first rise
    dt = 1e-4
    t = np.arange(0, 12, dt)
    on = np.zeros(t.size, bool)
    for e in events:
        on |= (t >= e) & (t < e + params.T_RISE)
    r = np.zeros(t.size)
    for k in range(1, t.size):
        r[k] = r[k - 1] + dt * (a * (3.0 - r[k - 1]) if on[k - 1] else -b * r[k - 1])
    assert np.allclose(parts.synapse_trace(events, t, alpha=a, beta=b, g_max=3.0), r, atol=2e-3)


def test_wiring_inside_a_channel():
    for pre, post, sources in (("stn", "gpe", 1), ("gpe", "gpi", 3)):
        pairs = parts.own_channel_pairs(pre, post)
        assert np.all(np.bincount(pairs[:, 0], minlength=params.N[pre]) == params.FANOUT[f"{pre}_{post}"])
        assert np.all(np.bincount(pairs[:, 1], minlength=params.N[post]) == sources)
    with pytest.raises(ValueError):
        parts.own_channel_pairs("stn", "gpi")


def test_dopamine_scaling():
    r = params.normal_over_mptp
    assert [r(p) for p in ("ctx_stn", "str_gpe", "gpe_stn", "gpe_gpi")] == [0.8] * 4
    assert r("stn_gpe") == 1.6 and r("stn_gpi") == r("gpe_gpe") == r("str_gpi") == 1.0
    with pytest.raises(ValueError):
        r("stn")


def test_active_phases():
    rng = np.random.default_rng(1)
    n = 40000
    ph = np.array(parts.active_phases(rng, n * 62.5, 0.25, MADE_UP_INTERVALS))
    assert len(ph) / n == pytest.approx(0.25, abs=0.01)
    length, lag = ph[:, 1] - ph[:, 0], ph[:, 0] % 62.5
    assert length.mean() == pytest.approx(25, abs=0.2) and length.std() == pytest.approx(5, abs=0.2)
    assert lag.mean() == pytest.approx(5, abs=0.05)


def test_input_train():
    kw = dict(background_mean=75.0, intervals=MADE_UP_INTERVALS)
    quiet = parts.input_train(np.random.default_rng(2), 60000.0, p_active=0.0, **kw)
    assert np.diff(quiet).mean() == pytest.approx(75, abs=0.2)
    busy = parts.input_train(np.random.default_rng(2), 60000.0, p_active=0.25, **kw)
    assert busy.size > quiet.size and np.all(np.diff(busy) > 0) and busy[-1] < 60000
    assert np.array_equal(busy, parts.input_train(np.random.default_rng(2), 60000.0, p_active=0.25, **kw))


def test_settings_that_cannot_work_are_refused():
    nan = float("nan")
    with pytest.raises(ValueError):
        InputIntervals(background_sd=1.0, active_mean=nan, active_sd=1.0)
    with pytest.raises(ValueError):
        CellSettings(e_na=nan, e_k=0, e_ca=0, e_leak=0, cm=1, area=1)
    for mean in (0.0, nan):
        with pytest.raises(ValueError):
            parts.input_train(np.random.default_rng(0), 100.0, p_active=0.0, background_mean=mean, intervals=MADE_UP_INTERVALS)


def test_dbs():
    block = parts.central_block()
    assert (block[0], block[-1], block.size) == (30, 69, 40)
    assert parts.central_block(0.0).size == 0 and parts.central_block(1.0).size == 100
    t, cell = parts.dbs_events(np.random.default_rng(3), 10000.0)
    assert set(cell) == set(block)
    assert cell.size / (1360 * 40) == pytest.approx(0.8, abs=0.01)
    assert np.unique(t).size == 1360
