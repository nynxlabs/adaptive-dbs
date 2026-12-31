"""The code, not the paper's results: made-up currents, strengths and curves, nothing compared with a printed result."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from adapters.interface import Plant, StimCommand, StimCommandError
from adapters.phase_response import PhaseResponse
from plants.parkinsons.moehlis2026 import (
    MEAN_V,
    SPIKES,
    MoehlisPlant,
    Population,
    PopulationConfig,
    cycle,
    fitted_exponent,
    order_parameter,
    phase_difference,
    phases,
)
from plants.parkinsons.moehlis2026.neurons import reduced

I_TEST = 14.0  # not the paper's baseline current
CFG = PopulationConfig(n=8, i_b=I_TEST, alpha=0.1, noise_d=0.3)
SINE = PhaseResponse(2 * math.pi, 0.0, np.zeros(1), np.array([0.3]))


def test_neuron_against_a_second_writing():
    for v, n in ((-47.0, 0.41), (12.5, 0.6), (-80.0, 0.3)):
        am, bm = 0.1 * (v + 40) / (1 - math.exp(-(v + 40) / 10)), 4 * math.exp(-(v + 65) / 18)
        an, bn = 0.01 * (v + 55) / (1 - math.exp(-(v + 55) / 10)), 0.125 * math.exp(-(v + 65) / 80)
        dv = 14 - 120 * (am / (am + bm)) ** 3 * (0.8 - n) * (v - 50) - 36 * n**4 * (v + 77) - 0.3 * (v + 54.4)
        assert reduced(v, n, 14.0) == pytest.approx((dv, an * (1 - n) - bn * n))
    for v in (-40.0, -55.0):  # the printed rates are 0/0 here
        np.testing.assert_allclose(reduced(v, 0.4, 14.0), reduced(v + 1e-5, 0.4, 14.0), rtol=1e-4, atol=1e-4)


def test_cycle_closes_at_a_voltage_peak():
    c = cycle(I_TEST)
    assert len(c.phase_response().cos) == 200  # Section 2.3
    end = solve_ivp(lambda t, x: reduced(*x, I_TEST), (0, c.period_ms), c.peak, rtol=1e-10, atol=1e-12).y[:, -1]
    np.testing.assert_allclose(end, c.peak, atol=1e-5)
    assert abs(reduced(*c.peak, I_TEST)[0]) < 1e-4 and c.peak[0] == pytest.approx(c.states[:, 0].max(), abs=1e-3)


def test_response_curve_predicts_the_shift_of_a_small_kick():
    c = cycle(I_TEST)

    def spike_time(x):
        def peak(t, y):
            return reduced(*y, I_TEST)[0] if y[0] > 0 else -1.0
        peak.direction = -1.0
        return solve_ivp(lambda t, y: reduced(*y, I_TEST), (0, 6.5 * c.period_ms), x, events=peak, rtol=1e-11, atol=1e-12,
                         method="DOP853").t_events[0][-1]

    for share in (0.35, 0.6, 0.85):
        i = int(share * len(c.states))
        early, late = (spike_time(c.states[i] + [kick, 0.0]) for kick in (0.01, -0.01))
        assert 2 * math.pi / c.period_ms * (late - early) / 0.02 == pytest.approx(c.response[i], rel=1e-2, abs=1e-4)


def test_pairs():
    t, phi = phase_difference(SINE, np.zeros(401), SINE.period_ms, 0.2, 3)
    np.testing.assert_allclose(phi, 0.2, atol=1e-9)
    assert len(phi) == 601 and t[-1] == pytest.approx(3 * SINE.period_ms)
    assert fitted_exponent(t, phi) == pytest.approx(0.0, abs=1e-9)
    assert fitted_exponent(t, 0.1 * np.exp(0.03 * t)) == pytest.approx(0.03)
    # against an independent integrator, on a stimulus shifted until neuron 1 ends on time
    def end(shift):
        return solve_ivp(lambda x, y: 1 + 0.3 * np.sin(y) * (0.4 * np.cos(x) + 0.3 * np.sin(x) + shift * np.sin(x)),
                         (0, SINE.period_ms), [0.0, 0.2], rtol=1e-11, atol=1e-12).y[:, -1]
    shift = brentq(lambda b: end(b)[0] - 2 * math.pi, -1.0, 1.0, xtol=1e-12)
    s = np.linspace(0, SINE.period_ms, 2001)
    t, phi = phase_difference(SINE, 0.4 * np.cos(s) + (0.3 + shift) * np.sin(s), SINE.period_ms, 0.2, 1)
    assert phi[-1] == pytest.approx(np.diff(end(shift))[0], abs=1e-7) and abs(phi[-1] - 0.2) > 1e-3
    with pytest.raises(ValueError, match="2 pi"):
        phase_difference(PhaseResponse(7.0, 0.3, np.zeros(1), np.zeros(1)), np.full(401, 0.2), 7.0, 0.2, 1)


def test_noise_free_neurons_follow_the_cycle():
    p = Population(PopulationConfig(n=3, i_b=I_TEST, alpha=0.1, noise_d=0.0, dt_ms=0.001), 0)
    p.advance(4000)
    i = 4.0 / p.cycle.period_ms * len(p.cycle.states)
    want = [np.interp(i, np.arange(len(p.cycle.states)), p.cycle.states[:, k]) for k in (0, 1)]
    assert np.ptp(p.v) == 0.0
    np.testing.assert_allclose([p.v[0], p.n[0]], want, rtol=2e-2)


@pytest.mark.parametrize("noise, size", [("intensity_2d", math.sqrt(0.6 * 0.01)), ("intensity_d", math.sqrt(0.3 * 0.01)),
                                         ("per_step", math.sqrt(0.6) * 0.01)])
def test_noise_readings_have_the_step_size_they_claim(noise, size):
    p = Population(PopulationConfig(n=20_000, i_b=I_TEST, noise_d=0.3, noise=noise), 1)
    p.advance(1, u=5.0)
    assert p.v.std() == pytest.approx(size, rel=0.03)


def one_step(config, v, n, s, u=0.0):
    """dV over one noise-free step, divided by dt and with the isolated neuron taken out."""
    p = Population(config, 0)
    p.v[:], p.n[:], p.s[:] = v, n, s
    p.advance(1, u)
    return (p.v - v) / config.dt_ms - reduced(np.array(v), np.array(n), p.currents)[0], p


def test_every_coupling_against_its_printed_sum():
    v, n, s = [-60.0, -55.0, -70.0, -40.0, -62.0], [0.4] * 5, [0.0, 1.0, 0.3, 0.0, 2.0]
    base = dict(n=5, i_b=I_TEST, noise_d=0.0, alpha=0.3)
    got, _ = one_step(PopulationConfig(**base), v, n, s, u=1.5)
    np.testing.assert_allclose(got, [0.3 / 5 * sum(b - a for b in v) + 1.5 for a in v], atol=1e-8)
    config = PopulationConfig(**base, alpha_sd_share=0.4, missing_share=0.3)
    a = config.strengths()
    got, _ = one_step(config, v, n, s)
    np.testing.assert_allclose(got, [sum(a[i, j] * (v[j] - v[i]) for j in range(5)) / 5 for i in range(5)], atol=1e-8)
    config = PopulationConfig(**base, coupling="synaptic")
    got, p = one_step(config, v, n, s)
    np.testing.assert_allclose(got, [0.06 / 5 * sum(s[j] for j in range(5) if j != i) * (0.0 - v[i]) for i in range(5)], atol=1e-8)
    np.testing.assert_allclose(p.s, np.array(s) * math.exp(-0.01 / 2.0))
    _, p = one_step(config, [-0.01] * 5, [0.3] * 5, s)  # all cross 0 mV
    np.testing.assert_allclose(p.s, np.array(s) * math.exp(-0.01 / 2.0) + 1.0)


def test_drawn_networks_and_currents():
    c = PopulationConfig(n=200, alpha=0.3, alpha_sd_share=0.2, missing_share=0.25, i_b_sd=0.5, draw_seed=3)
    a, off = c.strengths(), ~np.eye(200, dtype=bool)
    assert np.array_equal(a, a.T) and not np.diag(a).any() and np.array_equal(a, c.strengths())
    assert (a[off] == 0).mean() == pytest.approx(0.25, abs=1e-4)
    kept = a[off][a[off] != 0]
    assert kept.mean() == pytest.approx(0.3, rel=0.01) and kept.std() == pytest.approx(0.06, rel=0.03)
    d = PopulationConfig(n=200, alpha=0.3, alpha_sd_share=0.2, missing_share=0.25, symmetric=False).strengths()
    assert not np.array_equal(d, d.T) and (d[off] == 0).mean() == pytest.approx(0.25, abs=1e-4)
    double = PopulationConfig(n=200, i_b_sd=1.0, draw_seed=3).currents()
    np.testing.assert_allclose(double - 10.0, 2 * (c.currents() - 10.0))
    assert c.currents().std() == pytest.approx(0.5, rel=0.15)
    for bad in ({"noise": "white"}, {"coupling": "synaptic", "missing_share": 0.1}, {"dt_ms": 0.0}):
        with pytest.raises(ValueError):
            PopulationConfig(**bad)


def test_equal_strengths_as_a_matrix_change_nothing(monkeypatch):
    fast = Population(CFG, 5)
    monkeypatch.setattr(PopulationConfig, "strengths", lambda self: np.full((8, 8), 0.1))
    slow = Population(CFG, 5)
    fast.advance(500), slow.advance(500)
    np.testing.assert_allclose(fast.v, slow.v, rtol=1e-7)


def test_phase_of_points_on_the_cycle():
    c = cycle(I_TEST)
    idx = (np.array([0.1, 0.4, 0.7, 0.95]) * len(c.states)).astype(int)
    theta = phases(c.states[idx, 0], c.states[idx, 1], c.period_ms, I_TEST)
    np.testing.assert_allclose(theta, 2 * np.pi * idx / len(c.states), atol=2e-3)
    assert order_parameter(np.zeros(5)) == (1.0, 0)
    assert order_parameter(np.array([0.0, np.pi, np.nan]))[0] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(phases(np.array([-65.0]), np.array([0.4]), 12.0, 0.0)[0])  # rests, never spikes
    with pytest.raises(ValueError):
        Population(PopulationConfig(n=2, i_b_sd=0.1), 0).order_parameter()


def test_plant_interface():
    plant = MoehlisPlant(CFG, 7, max_current=3.0)
    assert isinstance(plant, Plant)
    on = plant.step(0.0002, StimCommand(amplitude=-2.0, on=True))
    assert len(on.observation.values[MEAN_V]) == len(on.observation.values[SPIKES]) == 4
    assert np.sum(on.pulses.amplitude**2 * on.pulses.pulse_width_ms) == pytest.approx(4.0 * 0.2)
    assert len(plant.step(0.0002, StimCommand(on=False)).pulses) == 0
    with pytest.raises(StimCommandError):
        plant.step(0.0002, StimCommand(amplitude=3.5))
    with pytest.raises(StimCommandError):
        plant.step(0.0002, StimCommand(frequency_hz=130.0))
    with pytest.raises(ValueError):
        plant.step(0.00012, StimCommand())


@pytest.mark.parametrize("extra", [{}, {"coupling": "synaptic"}, {"alpha_sd_share": 0.2, "i_b_sd": 0.2}])
def test_plant_repeats_and_doesnt_depend_on_the_step_length(extra):
    config = PopulationConfig(n=8, i_b=I_TEST, noise_d=0.3, **extra)
    a, b = MoehlisPlant(config, 7, max_current=3.0), MoehlisPlant(config, 8, max_current=3.0)
    one = a.step(0.02, StimCommand(amplitude=1.0, on=True)).observation.values
    b.reset(7)
    parts = [b.step(0.005, StimCommand(amplitude=1.0, on=True)).observation.values for _ in range(4)]
    for name in (MEAN_V, SPIKES):
        np.testing.assert_array_equal(one[name], np.concatenate([p[name] for p in parts]))
    assert one[SPIKES].sum() > 0
    b.reset(8)
    assert not np.array_equal(b.step(0.02, StimCommand(amplitude=1.0, on=True)).observation.values[MEAN_V], one[MEAN_V])
