"""Tests of the parts. Every value passed for a constant we didn't find in the paper is made up to exercise the
code: round numbers, not estimates of the paper's."""
import inspect

import numpy as np
import pytest

from plants.parkinsons.shi2021 import params, parts


def test_constants_we_did_not_find_have_no_defaults():
    for fn in (parts.synaptic_current, parts.h_inf, parts.first_order_rate, parts.cortical_current):
        for p in inspect.signature(fn).parameters.values():
            assert p.default is inspect.Parameter.empty, (fn.__name__, p.name)


def test_wiring():
    w = parts.random_wiring(np.random.default_rng(0))
    assert set(w) == set(params.FAN_IN)
    for m in w.values():
        assert m.shape == (10, 10) and set(np.unique(m)) == {0.0, 1.0}
        assert np.all(m.sum(axis=1) == 2)       # fan-in is fixed, fan-out isn't
    assert np.all(np.diag(w["gpe", "gpe"]) == 0)
    again = parts.random_wiring(np.random.default_rng(0))
    other = parts.random_wiring(np.random.default_rng(1))
    assert all(np.array_equal(w[k], again[k]) for k in w)
    assert any(not np.array_equal(w[k], other[k]) for k in w)


def test_synaptic_current_sums_the_presynaptic_cells():
    w = np.zeros((10, 10))
    w[3, [1, 7]] = 1
    s = np.arange(10.0)
    i = parts.synaptic_current(np.full(10, -60.0), s, w, g=0.5, e_rev=-80.0)
    assert i[3] == pytest.approx(0.5 * 20 * (1 + 7)) and np.count_nonzero(i) == 1


def test_crosses_threshold_only_upwards():
    before, now = np.array([-20.0, -5.0, 0.0, -30.0]), np.array([-10.0, 5.0, -20.0, -11.0])
    assert parts.crosses_threshold(before, now).tolist() == [1, 0, 0, 0]


def alpha_response(width, dt=params.DT, t_end=60.0):
    s = z = 0.0
    out = []
    for k in range(round(t_end / dt)):
        ds, dz = parts.alpha_synapse_rates(s, z, float(k < round(width / dt)))
        s, z = s + dt * ds, z + dt * dz
        out.append(s)
    return np.array(out)


def test_alpha_synapse_is_critically_damped_with_a_5_ms_peak():
    # Eq. 5's constants: x^2 + 0.4 x + 0.04 = (x + 0.2)^2, so a brief u gives 0.0234 w t exp(-t/5)
    dt = params.DT
    s = alpha_response(dt)
    t = dt * np.arange(s.size)                  # from the end of the first step, when Euler has kicked z
    assert t[s.argmax()] == pytest.approx(5.0, abs=0.05)
    np.testing.assert_allclose(s, 0.0234 * dt * t * np.exp(-t / 5), atol=5e-3 * s.max())


def test_alpha_synapse_size_follows_how_long_u_stays_on():
    # the duration of u scales S: 1 ms against one 0.01 ms step is about 100 times
    assert alpha_response(1.0).max() / alpha_response(params.DT).max() == pytest.approx(100, rel=0.02)
    assert alpha_response(60.0)[-1] == pytest.approx(0.0234 / 0.04, rel=1e-3)    # u held at 1


def test_first_order_synapse():
    k = dict(a=2.0, b=0.5, theta_pre=20.0, theta=-50.0, sigma=2.0)
    assert parts.h_inf(-50.0, theta=-50.0, sigma=2.0) == pytest.approx(0.5)
    assert parts.h_inf(100.0, theta=-50.0, sigma=2.0) <= 1.0
    # far above threshold: steady state a/(a + b); far below: pure decay
    assert parts.first_order_rate(0.8, 40.0, **k) == pytest.approx(0.0, abs=1e-9)
    assert parts.first_order_rate(0.8, -90.0, **k) == pytest.approx(-0.4, abs=1e-9)


def test_cortical_input():
    g = parts.cortical_conductance(np.array([0.0, 50.0, 150.0]), g_min=0.8, freq_hz=5.0)
    np.testing.assert_allclose(g, [0.8, 0.81, 0.79])
    assert parts.cortical_current(0.0, 3.0, g_min=0.8, freq_hz=25.0) == 0.0
    assert parts.cortical_current(-60.0, 0.0, g_min=0.8, freq_hz=25.0) == pytest.approx(-48.0)


def test_input_current_signs():
    pd = "parkinsonian"
    quiet = parts.input_current("gpe", pd, from_gpe=0.0, from_stn=0.0, i_str_gpe=0.0)
    assert quiet == 7.0
    w = np.eye(10)
    v, s = np.full(10, -60.0), np.ones(10)
    excit = parts.synaptic_current(v, s, w, g=1.0, e_rev=0.0)
    inhib = parts.synaptic_current(v, s, w, g=1.0, e_rev=-80.0)
    assert np.all(parts.input_current("gpe", pd, from_gpe=0.0, from_stn=excit, i_str_gpe=0.0) > quiet)
    assert np.all(parts.input_current("gpe", pd, from_gpe=inhib, from_stn=0.0, i_str_gpe=0.0) < quiet)
    assert parts.input_current("gpe", pd, from_gpe=0.0, from_stn=0.0, i_str_gpe=-14.0) == -7.0
    assert parts.input_current("gpi", pd, from_gpe=0.0, from_stn=0.0) == 15.0
    cortex = parts.cortical_current(-60.0, 0.0, g_min=0.8, freq_hz=5.0)
    assert parts.input_current("stn", "healthy", from_gpe=0.0, from_cortex=cortex) == pytest.approx(81.0)


@pytest.mark.parametrize("post, kw", [
    ("stn", dict(from_stn=0.0)), ("stn", dict(i_str_gpe=-2.0)), ("gpe", dict(i_str_gpe=-2.0)),
    ("gpe", dict(from_stn=0.0)), ("gpi", dict(from_stn=0.0, i_str_gpe=-2.0)),
    ("gpi", dict(from_stn=0.0, from_cortex=1.0)),
])
def test_input_current_refuses_wrong_inputs(post, kw):
    with pytest.raises(ValueError):
        parts.input_current(post, "healthy", from_gpe=0.0, **kw)
