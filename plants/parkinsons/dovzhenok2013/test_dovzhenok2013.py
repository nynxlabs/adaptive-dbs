"""Checks of the code on made-up parameters: signs, wiring, integration, electrodes, the interface.
Nothing here says how the paper's network behaves."""
from dataclasses import fields, replace

import numpy as np
import pytest

from adapters import Adapter
from adapters.interface import Plant, StimCommand, StimCommandError, StimLimits, StimState
from controllers.parkinsons.baselines import ContinuousDBS
from plants.parkinsons.dovzhenok2013 import (
    SITES, CellParams, DBSDrive, DovzhenokPlant, ElectrodeArray, Electrodes, Network, NetworkParams, SynapseParams,
)
from plants.parkinsons.dovzhenok2013.model import CA, H, NK, R, S, V, ring_sum
from plants.parkinsons.dovzhenok2013.toy import toy_params

V0 = (-70.0, -50.0)
TOY = toy_params()


def net(p=TOY, seed=0, dt=0.05, lanes=1):
    return Network(p, seed, v0_range=V0, dt_ms=dt, lanes=lanes)


def test_every_parameter_is_required():
    for cls in (CellParams, SynapseParams, NetworkParams):
        for f in fields(cls):
            with pytest.raises(AttributeError):
                getattr(cls, f.name)  # a dataclass default would be a class attribute


def test_each_gpe_cell_inhibits_three_neighbours_on_the_ring():
    s = np.zeros((1, 10))
    s[0, 9] = 1.0  # the 10th GPe cell reaches STN 9, 10 and 1 (Methods)
    assert np.nonzero(ring_sum(s)[0])[0].tolist() == [0, 8, 9]


def test_each_stn_cell_excites_its_own_gpe_cell():
    a = net()
    base = a.derivatives(a.stn, a.gpe, 0.0)[1][V, 0]
    stn = a.stn.copy()
    stn[S, 0, 3] += 0.5
    change = a.derivatives(stn, a.gpe, 0.0)[1][V, 0] - base
    assert change[3] > 0 and np.count_nonzero(change) == 1


def test_current_balance_term_by_term():
    """One STN cell against the printed equations, written out again with plain numbers."""
    a = net()
    a.stn[CA] = 3.0
    c, q = TOY.stn, TOY.gpe_to_stn
    v, n, h, r, ca, s = (a.stn[i, 0, 0] for i in range(6))
    f = lambda fn, x: float(fn(np.array([x]))[0])  # noqa: E731
    I_L, I_K = c.g_L * (v - c.V_L), c.g_K * n**4 * (v - c.V_K)
    I_Na = c.g_Na * f(c.m_inf, v) ** 3 * h * (v - c.V_Na)
    I_T = c.g_T * f(c.a_inf, v) ** 3 * f(c.b_inf, r) ** 2 * (v - c.V_Ca)
    I_Ca = c.g_Ca * f(c.s_inf, v) ** 2 * (v - c.V_Ca)
    I_AHP = c.g_AHP * (ca / (ca + c.k_1)) * (v - c.V_K)
    g = a.gpe[S, 0]
    I_syn = q.g * (v - q.V_syn) * (g[9] + g[0] + g[1])
    d = a.derivatives(a.stn, a.gpe, 7.0)[0][:, 0, 0]
    assert d[V] == pytest.approx((-I_L - I_K - I_Na - I_T - I_Ca - I_AHP - I_syn + c.I_app + 7.0) / c.C)
    assert d[CA] == pytest.approx(c.eps * (-I_Ca - I_T - c.k_Ca * ca))
    e = TOY.stn_to_gpe
    assert d[S] == pytest.approx(e.alpha * f(e.H_inf, v - e.theta) * (1 - s) - e.beta * s)
    assert d[NK] == pytest.approx((f(c.n_inf, v) - n) / f(c.tau_n, v))


def test_start_is_at_rest_except_the_voltage():
    a = net()
    for y, d in zip((a.stn, a.gpe), a.derivatives(a.stn, a.gpe, 0.0)):
        assert np.abs(d[[NK, H, R, S]]).max() < 1e-12 and np.abs(d[CA]).max() < 1e-9
        assert np.ptp(y[V]) > 1.0
    assert not np.array_equal(net(seed=1).stn, a.stn)


def test_rk4_is_fourth_order():
    def end(dt):
        a = net(dt=dt)
        for _ in range(round(4.0 / dt)):
            a.step(2.0)
        return np.concatenate([a.stn, a.gpe])
    # 16 for order 4, 8 for order 3. Coarser steps than these haven't settled yet (10 at 0.05 ms).
    coarse, mid, fine = (end(dt) for dt in (0.0125, 0.00625, 0.003125))
    assert np.abs(coarse - mid).max() / np.abs(mid - fine).max() > 11


def test_lanes_match_single_runs():
    many = net(TOY.at(np.array([[0.5], [1.5]]), 5.0), lanes=2)
    ones = [net(TOY.at(g, 5.0)) for g in (0.5, 1.5)]
    for _ in range(400):
        for a in (many, *ones):
            a.step()
    np.testing.assert_allclose(many.stn, np.concatenate([a.stn for a in ones], axis=1), rtol=1e-9)
    assert not np.allclose(many.stn[V, 0], many.stn[V, 1])


# --------------------------------------------------------------- electrodes


@pytest.mark.parametrize("setup, w2, percent", [  # captions of Figs. 5 and 6
    ("two_apart", 0.0, 50), ("two_apart", 0.1, 70), ("three_adjacent", 0.0, 50), ("three_adjacent", 0.1, 70),
    ("one", 0.0, 30), ("one", 0.1, 50), ("two_adjacent", 0.0, 40), ("two_adjacent", 0.1, 60),
    ("three_apart", 0.0, 70), ("three_apart", 0.1, 90)])
def test_stimulated_share_is_the_printed_one(setup, w2, percent):
    assert Electrodes(SITES[setup], 0.3, w2).stimulated_fraction == pytest.approx(percent / 100)


def test_recording_and_spread_weights():
    a = ElectrodeArray([Electrodes((1,), 0.3, 0.1)])
    i = np.arange(1.0, 11.0)[None]
    assert a.lfp(i, 5.0)[0, 0] == pytest.approx(-(1 + 0.3 * (10 + 2) + 0.1 * (9 + 3)) + 5.0)
    np.testing.assert_allclose(a.spread(np.full((1, 10), 2.0))[0], [2, 0.6, 0.2, 0, 0, 0, 0, 0, 0.2, 0.6])


def test_bad_sites_are_refused():
    for sites in ((), (0,), (11,), (5, 5)):
        with pytest.raises(ValueError):
            Electrodes(sites, 0.3, 0.0)


# --------------------------------------------------------------- the shared interface


def plant(seed=0, **stim):
    drive = DBSDrive(StimLimits(frequency_hz=(1.0, 250.0), amplitude=(0.0, 50.0), pulse_width_ms=(0.05, 5.0), on_off=True),
                     replace(StimState(100.0, 10.0, 0.13, False), **stim))
    return DovzhenokPlant(TOY, Electrodes((5, 7), 0.3, 0.0), drive, seed, v0_range=V0, dt_ms=0.05)


def test_plant_interface():
    p = plant()
    assert isinstance(p, Plant)
    a = p.step(0.02, StimCommand(on=True))
    assert set(a.observation.values) == {"stn_lfp_5", "stn_lfp_7"} and len(a.observation.values["stn_lfp_5"]) == 20
    assert len(a.pulses) == 2
    p.reset()
    b = p.step(0.02, StimCommand(on=True))
    np.testing.assert_array_equal(a.observation.values["stn_lfp_5"], b.observation.values["stn_lfp_5"])
    with pytest.raises(StimCommandError):
        p.step(0.01, StimCommand(amplitude=99.0))
    with pytest.raises(ValueError):
        p.step(0.0005, StimCommand())


def test_split_steps_change_nothing_and_pulses_keep_their_charge():
    whole, split = plant(on=True, pulse_width_ms=3.0), plant(on=True, pulse_width_ms=3.0)
    x = whole.step(0.02, StimCommand()).observation.values["stn_lfp_5"]
    y = np.concatenate([split.step(0.002, StimCommand()).observation.values["stn_lfp_5"] for _ in range(10)])
    np.testing.assert_allclose(x, y, rtol=1e-9)
    p = plant(on=True)
    pulses = p._clock.pulses(0.0, 0.01, p._stim)
    assert p._drive(pulses, 200).sum() * 0.05 == pytest.approx(10.0 * 0.13)


def test_a_shared_controller_runs_on_it():
    c = ContinuousDBS(130.0, control_period_s=0.01)
    run = Adapter(c, plant()).run(0.03, seed=0)
    assert run is not None
