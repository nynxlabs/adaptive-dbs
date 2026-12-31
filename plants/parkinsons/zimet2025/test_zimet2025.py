"""The code, not the paper's results: made-up curves, currents and strengths, nothing compared with a printed result."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from adapters.interface import Plant, StimCommand, StimCommandError
from adapters.phase_response import PhaseResponse
from plants.parkinsons.zimet2025 import (
    MEAN_V,
    SPIKES,
    Population,
    PopulationConfig,
    ZimetPlant,
    cycle,
    order_parameter,
    phases,
    run_pair,
    sinusoidal,
    sniper,
)
from plants.parkinsons.zimet2025 import neurons as nr

I_TEST = 14.0  # not the paper's baseline current
CFG = PopulationConfig(n=8, i_b=I_TEST, coupling=0.1, noise_d=0.3)


@pytest.fixture(scope="module", params=["full", "reduced"])
def orbit(request):
    return cycle(request.param, I_TEST)


def test_rates_match_the_printed_forms():
    v = np.array([-80.0, -61.0, -12.5, 30.0])
    an, bn = nr.n_rates(v)
    am, bm = nr.m_rates(v)
    ah, bh = nr.h_rates(v)
    np.testing.assert_allclose(an, 0.01 * (v + 55) / (1 - np.exp(-(v + 55) / 10)))
    np.testing.assert_allclose(am, 0.1 * (v + 40) / (1 - np.exp(-(v + 40) / 10)))
    np.testing.assert_allclose(bn, 0.125 * np.exp(-(v + 65) / 80))
    np.testing.assert_allclose(bm, 4 * np.exp(-(v + 65) / 18))
    np.testing.assert_allclose(ah, 0.07 * np.exp(-(v + 65) / 20))
    np.testing.assert_allclose(bh, 1 / (1 + np.exp(-(v + 35) / 10)))
    assert nr.n_rates(-55.0)[0] == pytest.approx(0.1) and nr.m_rates(-40.0)[0] == pytest.approx(1.0)


def test_neurons_against_a_second_writing():
    v, n, m, h = -47.0, 0.41, 0.2, 0.33
    na = 120 * (v - 50)
    rest = 14 - 36 * n**4 * (v + 77) - 0.3 * (v + 54.4)
    dn = 0.01 * (v + 55) / (1 - math.exp(-(v + 55) / 10)) * (1 - n) - 0.125 * math.exp(-(v + 65) / 80) * n
    am, bm = 0.1 * (v + 40) / (1 - math.exp(-(v + 40) / 10)), 4 * math.exp(-(v + 65) / 18)
    f = nr.full(v, n, m, h, 14.0)
    assert f[0] == pytest.approx(rest - na * m**3 * h) and f[1] == pytest.approx(dn)
    assert f[2] == pytest.approx(am * (1 - m) - bm * m)
    g = nr.reduced(v, n, 14.0)
    assert g[0] == pytest.approx(rest - na * (am / (am + bm)) ** 3 * (0.8 - n)) and g[1] == pytest.approx(dn)


def test_cycle_closes_at_a_voltage_peak(orbit):
    f = nr.MODELS[orbit.model]
    end = solve_ivp(lambda t, x: f(*x, I_TEST), (0, orbit.period_ms), orbit.peak, rtol=1e-10, atol=1e-12).y[:, -1]
    np.testing.assert_allclose(end, orbit.peak, atol=1e-5)
    assert abs(f(*orbit.peak, I_TEST)[0]) < 1e-4
    assert orbit.peak[0] == pytest.approx(orbit.states[:, 0].max(), abs=1e-3)


def test_response_curve_predicts_the_shift_of_a_small_kick(orbit):
    f = nr.MODELS[orbit.model]
    omega = 2 * math.pi / orbit.period_ms

    def spike_time(x):
        def peak(t, y):
            return f(*y, I_TEST)[0] if y[0] > 0 else -1.0
        peak.direction = -1.0
        sol = solve_ivp(lambda t, y: f(*y, I_TEST), (0, 6.5 * orbit.period_ms), x, events=peak, rtol=1e-11, atol=1e-12, method="DOP853")
        return sol.t_events[0][-1]

    for share in (0.35, 0.6, 0.85):
        i = int(share * len(orbit.states))
        shifts = []
        for kick in (0.01, -0.01):
            x = orbit.states[i].copy()
            x[0] += kick
            shifts.append(spike_time(x))
        assert omega * (shifts[1] - shifts[0]) / 0.02 == pytest.approx(orbit.response[i], rel=1e-2, abs=1e-4)


def test_fourier_fit_and_derivatives():
    p = PhaseResponse(7.0, 0.3, np.array([0.2, 0.0, -0.4]), np.array([0.1, 0.5, 0.0]))
    theta = 2 * np.pi * np.arange(64) / 64
    z, d, dd = p.evaluate(theta)
    q = PhaseResponse.fit(7.0, z, 3)
    np.testing.assert_allclose([q.mean, *q.cos, *q.sin], [p.mean, *p.cos, *p.sin], atol=1e-14)
    e = 1e-5
    np.testing.assert_allclose((p.evaluate(theta + e)[0] - p.evaluate(theta - e)[0]) / (2 * e), d, atol=1e-8)
    np.testing.assert_allclose((p.evaluate(theta + e)[1] - p.evaluate(theta - e)[1]) / (2 * e), dd, atol=1e-7)
    np.testing.assert_allclose(sinusoidal(0.3).evaluate(theta)[0], 0.3 * np.sin(theta), atol=1e-14)
    np.testing.assert_allclose(sniper(0.3).evaluate(theta)[0], 0.3 * (1 - np.cos(theta)), atol=1e-14)


def test_pair_without_stimulus_keeps_its_difference_and_refuses_a_stimulus_that_misses():
    p = sinusoidal(0.3)
    run = run_pair(p, np.zeros(401), p.period_ms, 0.2, cycles=3)
    np.testing.assert_allclose(run.phi, 0.2, atol=1e-9)
    assert run.cycles == 3 and run.t_ms[-1] == pytest.approx(3 * p.period_ms)
    assert run.fitted_exponent() == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError, match="2 pi"):
        run_pair(sniper(0.3), np.full(401, 0.2), p.period_ms, 0.2)


def test_noise_free_uncoupled_neurons_follow_the_cycle():
    c = PopulationConfig(n=3, i_b=I_TEST, coupling=0.1, noise_d=0.0, dt_ms=0.001)
    p = Population(c, 0)
    p.advance(4000)
    i = 4.0 / p.cycle.period_ms * len(p.cycle.states)
    want = np.array([np.interp(i, np.arange(len(p.cycle.states)), p.cycle.states[:, k]) for k in (0, 1)])
    assert np.ptp(p.v) == 0.0
    np.testing.assert_allclose([p.v[0], p.n[0]], want, rtol=2e-2)


def test_noise_and_coupling_in_one_step():
    c = PopulationConfig(n=20_000, i_b=I_TEST, coupling=2.0, noise_d=0.3)
    p = Population(c, 1)
    base = p.v[0] + c.dt_ms * nr.reduced(p.v[0], p.n[0], I_TEST)[0]
    p.advance(1, u=5.0)
    assert p.v.mean() == pytest.approx(base + 5.0 * c.dt_ms, abs=4 * c.kick / math.sqrt(c.n))
    assert p.v.std() == pytest.approx(math.sqrt(2 * 0.3 * 0.01), rel=0.03)
    spread = p.v.std()
    quiet = Population(PopulationConfig(n=2, i_b=I_TEST, coupling=2.0, noise_d=0.0), 0)
    quiet.v[:] = [-60.0, -60.0 + spread]
    quiet.n[:] = 0.4
    f = [nr.reduced(v, 0.4, I_TEST)[0] for v in quiet.v]
    want = quiet.v + 0.01 * (np.array(f) + 2.0 * (quiet.v.mean() - quiet.v))
    quiet.advance(1)
    np.testing.assert_allclose(quiet.v, want)
    assert PopulationConfig(noise="per_step", noise_d=0.3).kick == pytest.approx(math.sqrt(0.6) * 0.01)


def test_phase_of_points_on_the_cycle():
    o = cycle("reduced", I_TEST)
    idx = (np.array([0.1, 0.4, 0.7, 0.95]) * len(o.states)).astype(int)
    theta = phases(o.states[idx, 0], o.states[idx, 1], o.period_ms, I_TEST)
    np.testing.assert_allclose(theta, 2 * np.pi * idx / len(o.states), atol=2e-3)
    assert order_parameter(np.zeros(5)) == (1.0, 0)
    assert order_parameter(np.array([0.0, np.pi, np.nan]))[0] == pytest.approx(0.0, abs=1e-12)
    assert order_parameter(np.array([0.0, np.nan])) == (1.0, 1)
    # below threshold the neuron rests and never spikes
    assert np.isnan(phases(np.array([-65.0]), np.array([0.4]), 12.0, 0.0)[0])


def test_plant_interface():
    plant = ZimetPlant(CFG, 7, max_current=3.0)
    assert isinstance(plant, Plant)
    on = plant.step(0.0002, StimCommand(amplitude=-2.0, on=True))
    assert len(on.observation.values[MEAN_V]) == len(on.observation.values[SPIKES]) == 4
    assert np.sum(on.pulses.amplitude**2 * on.pulses.pulse_width_ms) == pytest.approx(4.0 * 0.2)
    np.testing.assert_allclose(on.pulses.times_s, 0.00005 * np.arange(4))
    assert len(plant.step(0.0002, StimCommand(on=False)).pulses) == 0
    with pytest.raises(StimCommandError):
        plant.step(0.0002, StimCommand(amplitude=3.5))
    with pytest.raises(StimCommandError):
        plant.step(0.0002, StimCommand(frequency_hz=130.0))
    with pytest.raises(ValueError):
        plant.step(0.00012, StimCommand())


def test_plant_repeats_and_doesnt_depend_on_the_step_length():
    a, b = ZimetPlant(CFG, 7, max_current=3.0), ZimetPlant(CFG, 8, max_current=3.0)
    one = a.step(0.02, StimCommand(amplitude=1.0, on=True)).observation.values
    b.reset(7)
    parts = [b.step(0.005, StimCommand(amplitude=1.0, on=True)).observation.values for _ in range(4)]
    for name in (MEAN_V, SPIKES):
        np.testing.assert_array_equal(one[name], np.concatenate([p[name] for p in parts]))
    b.reset(8)
    assert not np.array_equal(b.step(0.02, StimCommand(amplitude=1.0, on=True)).observation.values[MEAN_V], one[MEAN_V])
