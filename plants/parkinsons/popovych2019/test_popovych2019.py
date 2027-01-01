"""Popovych & Tass 2019 network: the printed values, the compiled right-hand side, the pulse, the
Plant interface and the measures. Short checks of the code, not results."""
import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.parkinsons.popovych2019 import NetworkParams, Numerics, PlantConfig, Popovych2019Plant, PulseShape
from plants.parkinsons.popovych2019 import analysis as an
from plants.parkinsons.popovych2019.model import CA, S, Network, _sigmoids, pulse_wave, rhs_reference

PERIOD = 1 / 130


def test_sigmoid_matches_exp():
    x = np.linspace(-60, 60, 20001)
    y = x.copy()
    _sigmoids(y)
    assert np.abs(y - 1 / (1 + np.exp(-x))).max() < 1e-12


@pytest.mark.parametrize("params", [
    NetworkParams(), NetworkParams(n=60, stn_from_gpe=(-2, -1, 1, 2), gpe_from_stn=(0, 1), g_gs=1.34, time_scale=1.5)])
def test_compiled_rhs_matches_the_equations(params):
    net = Network(params, seed=3)
    rng = np.random.default_rng(0)
    net.y[[0, 6]] = rng.uniform(-95, 45, (2, params.n))       # over the whole range of a spike
    net.y[[1, 2, 3, 7, 8, 9]] = rng.uniform(0, 1, (6, params.n))
    net.y[[CA, 6 + CA]] = rng.uniform(0, 1.5, (2, params.n))
    net.y[[S, 6 + S]] = rng.uniform(0, 1, (2, params.n))
    net.f[:] = 0.3, -0.02
    istim = rng.uniform(-20, 20, params.n)
    dy, df = net.rhs(istim)
    ry, rf = rhs_reference(params, net.y, net.f, net.iapp_stn, net.eps_gpe, istim)
    np.testing.assert_allclose(dy, ry, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(df, rf, rtol=1e-12)


def test_wiring_each_stn_excites_one_gpe_and_each_gpe_inhibits_three_stn():
    net = Network(seed=0)
    base, _ = net.rhs(np.zeros(200))
    net.y[6 + S, 0] = 0.5                         # one GPe cell, at the ring's seam
    hit = np.flatnonzero(net.rhs(np.zeros(200))[0][0] != base[0])
    assert hit.tolist() == [0, 1, 199]
    net = Network(seed=0)
    net.y[S, 7] = 0.5
    assert np.flatnonzero(net.rhs(np.zeros(200))[0][6] != base[6]).tolist() == [7]


def test_heterogeneity_draws_and_seeds():
    a, b, c = Network(seed=1), Network(seed=1), Network(seed=2)
    assert np.array_equal(a.y, b.y) and np.array_equal(a.iapp_stn, b.iapp_stn)
    assert not np.array_equal(a.iapp_stn, c.iapp_stn)
    assert abs(a.iapp_stn.mean() - 10) < 0.005 and 0.012 < a.iapp_stn.std() < 0.018
    assert abs(a.eps_gpe.mean() - 0.0055) < 1e-5 and 1.6e-5 < a.eps_gpe.std() < 2.4e-5


@pytest.mark.parametrize("gap", [0, 2, 5, 6.5, 8])
def test_pulse_shape(gap):
    # Eq. 7 and the supplement: balanced up to 5.49 ms, cut by the next pulse after, monophasic past 7.49
    num = Numerics(steps_per_ms=130 if gap == 6.5 else 65)
    k = num.steps_per_ms // 65
    w = pulse_wave(PulseShape(gap_ms=gap), num)
    assert len(w) == 500 * k and (w[:13 * k] == -10).all()
    up = np.flatnonzero(w == 1)
    if gap == 8:
        assert len(up) == 0
    elif gap == 6.5:
        assert len(up) == 1000 - 26 - 845 and w.sum() < 0
    else:
        assert len(up) == 130 and up[0] == 13 + 65 * gap and w.sum() == 0
    assert PulseShape().max_balanced_gap_ms == pytest.approx(5.49, abs=0.005)


def test_a_pulse_edge_off_the_grid_is_refused():
    with pytest.raises(ValueError, match="whole number"):
        pulse_wave(PulseShape(gap_ms=0.01), Numerics())


def test_halving_the_step_shrinks_the_error():
    # three pulse periods, in which most cells spike: the largest difference in v from a run at
    # a quarter of the step (0.09 mV at 1/65 ms, a spike-timing shift) falls well over sixfold
    out = []
    for m in (65, 130, 260):
        num = Numerics(steps_per_ms=m, record_every=m // 13)
        net = Network(numerics=num, seed=0)
        net.advance(np.tile(pulse_wave(PulseShape(), num), 3), 1.0)
        out.append(net.y[[0, 6]].copy())
    coarse, fine = (np.abs(o - out[2]).max() for o in out[:2])
    assert coarse < 0.2 and fine < coarse / 6


def test_filter_passes_its_own_frequency_with_unit_gain_and_no_shift():
    # text at Eq. 6: a_d = k_f keeps the LFP's amplitude, and x = u' is in phase with it at w
    p = NetworkParams()
    w = 2 * np.pi / p.filter_period_ms
    gain = 1j * w * p.filter_kf / (w * w - w * w + 1j * w * p.filter_alpha)
    assert gain == pytest.approx(1.0)


def test_plant_interface():
    plant = Popovych2019Plant(seed=4)
    assert isinstance(plant, Plant)
    r = plant.step(3 * PERIOD, StimCommand(amplitude=1.2, on=True))
    assert len(r.pulses) == 3 and r.pulses.times_s[1] == pytest.approx(PERIOD)
    x = r.observation.values["stn_lfp_filtered"]
    assert len(x) == 300 and np.isfinite(x).all()
    assert r.observation.t_end_s == pytest.approx(3 * PERIOD)
    first = plant.net.y.copy()
    plant.reset()
    for _ in range(3):                              # one long step equals three short ones
        plant.step(PERIOD, StimCommand(amplitude=1.2, on=True))
    assert np.array_equal(plant.net.y, first)
    assert len(plant.step(PERIOD, StimCommand(on=False)).pulses) == 0
    with pytest.raises(ValueError):
        plant.step(0.001, StimCommand())
    with pytest.raises(StimCommandError):
        plant.step(PERIOD, StimCommand(frequency_hz=60.0))
    with pytest.raises(StimCommandError):
        plant.step(PERIOD, StimCommand(amplitude=1e3))


def test_spin_up_is_unstimulated_time_before_zero():
    cfg = PlantConfig(spinup_s=0.05)
    a, bare = Popovych2019Plant(cfg, seed=3), Network(seed=3)
    bare.advance(np.zeros(50 * 65))
    assert np.array_equal(a.net.y, bare.y) and np.array_equal(a.net.f, bare.f) and a.net.t_ms == 0
    start = a.net.y.copy()
    a.step(PERIOD, StimCommand(amplitude=1.0, on=True))
    a.reset()
    assert np.array_equal(a.net.y, start)                 # the kept state isn't touched by a run
    b = Popovych2019Plant(cfg, seed=3, spun_up={3: (start * 1.0, a.net.f.copy())})
    assert np.array_equal(b.net.y, start)


def test_stimulus_profile_reaches_only_its_cells():
    prof = np.zeros(200)
    prof[:50] = 1.0
    a = Popovych2019Plant(PlantConfig(stim_profile=tuple(prof)), seed=0)
    b = Popovych2019Plant(seed=0)
    for p in (a, b):
        p.step(PERIOD, StimCommand(amplitude=2.0 if p is a else 0.0, on=True))
    moved = np.abs(a.net.y[0] - b.net.y[0]) > 1e-3
    assert moved[:50].all() and not moved[60:190].any()


# ---------------------------------------------------------------- measures


def test_burst_onsets_are_first_spikes():
    t = np.array([0, 5, 10, 100, 104, 210, 3.0])
    c = np.array([0, 0, 0, 0, 0, 0, 1])
    on = an.burst_onsets(t, c, 2, min_silence_ms=30)
    assert on[0].tolist() == [100, 210] and len(on[1]) == 0


def test_order_parameter_limits():
    grid = np.arange(200.0, 900.0, 10)
    same = [np.arange(0, 1200, 100.0)] * 10
    r, m = an.order_parameter(same, grid)
    assert np.allclose(r, 1) and (m == 10).all()
    spread = [np.arange(0, 1200, 100.0) + 10 * j for j in range(10)]
    assert np.abs(an.order_parameter(spread, grid)[0]).max() < 1e-12
    half = [np.arange(0, 1200, 100.0) + 50 * (j % 4 == 0) for j in range(8)]     # 6 against 2
    assert np.allclose(an.order_parameter(half, grid)[0], 0.5)
    r, m = an.order_parameter([np.array([0.0, 100.0])], np.array([50.0, 150.0]))
    assert m.tolist() == [1, 0] and np.isnan(r[1])


@pytest.mark.parametrize("turns", [0, 1, -2, 7])
def test_ring_turns_counts_waves_and_ignores_jitter(turns):
    j = np.arange(200)
    lag = 100 * turns * j / 200 + np.random.default_rng(0).uniform(-10, 10, 200)     # period 100 ms
    on = [np.arange(-10, 30) * 100.0 - x for x in lag]
    assert (an.ring_turns(on, np.arange(500, 1500, 70.0)) == turns).all()


def test_ring_turns_needs_every_cell():
    on = [np.arange(0, 2000, 100.0) for _ in range(200)]
    on[7] = np.array([0.0, 100.0])
    w = an.ring_turns(on, np.array([50.0, 500.0]))
    assert w[0] == 0 and np.isnan(w[1])


def test_lfp_burst_lengths_on_a_sine():
    # a sine is over its 75th percentile from 45 degrees and under its 65th from 153: 108 of 360
    r = 0.5 + 0.3 * np.sin(2 * np.pi * np.arange(0, 120, 0.01) / 20)
    L = an.lfp_burst_lengths(r)
    assert len(L) == 6 and np.allclose(L, 6.0, atol=0.1)


def test_lfp_period_comes_from_the_strongest_rhythm():
    t = np.arange(0, 50000, 1 / 13)
    x = 0.2 + np.sin(2 * np.pi * t / 103) + 0.5 * np.sin(2 * np.pi * t / 51.5)
    assert an.lfp_period_ms(x, 1 / 13) == pytest.approx(103, rel=2e-3)
