"""Checks of the code on cases with a known answer and on made-up curves (toy.py). None of them is a result about the paper."""
import numpy as np
import pytest

from plants.parkinsons.wilson2015 import (
    Curve,
    bin_centres,
    cluster_masses,
    clusters,
    curve_from_samples,
    density_before_pulse,
    lift,
    locking,
    lyapunov,
    settling,
    simulate,
    steady_state,
    stochastic_matrix,
    variance,
)
from plants.parkinsons.wilson2015.phase import _columns
from plants.parkinsons.wilson2015.toy import Z, pulse

NONE = Curve(np.zeros_like, np.zeros_like)
one = np.ones_like


def test_spline_reproduces_a_periodic_function_and_its_slope():
    f, t = pulse(3), np.linspace(0, 1, 77)
    c = curve_from_samples(np.arange(200) / 200, f(np.arange(200) / 200))
    assert np.allclose(c(t), f(t), atol=1e-6) and np.allclose(c.slope(t), f.slope(t), atol=1e-3)
    assert np.allclose(c(t + 2), c(t))
    with pytest.raises(ValueError):
        curve_from_samples([0.0, 0.5, 1.0], [0.0, 1.0, 0.0])


def test_map_is_drift_then_kick():
    f = pulse(2)
    s = np.array([0.1, 0.7])
    once = s + 0.4 + f(s + 0.4)
    assert np.allclose(lift(f, 0.4, 1, s)[0], once)
    assert np.allclose(lift(f, 0.4, 2, s)[0], once + 0.4 + f(once + 0.4))
    h = 1e-6
    assert np.allclose(lift(f, 0.4, 3, s)[1], (lift(f, 0.4, 3, s + h)[0] - lift(f, 0.4, 3, s - h)[0]) / (2 * h), atol=1e-6)


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_locking_finds_the_orbit(m):
    lock = locking(pulse(m), 1.0 / m, m)
    assert lock.clustered and len(lock.stable) == len(lock.unstable) == m
    assert clusters(pulse(m), 1.0 / m, 5) == m


def test_conditions_fail_when_they_should():
    assert clusters(NONE, 0.37, 5) is None  # a rotation has no fixed points
    # four stable points of g^(4), but two orbits of two: g advances by half a cycle
    two_orbits = locking(pulse(4, b=0.0), 0.5, 4)
    assert len(two_orbits.stable) == 4 and not two_orbits.one_orbit
    assert not locking(pulse(2, a=1.6), 0.5, 2).monotonic


def test_variance_matches_closed_form_and_simulation():
    # constant Z, no pulses: eps^2 times the elapsed time
    assert np.allclose(variance(NONE, one, 60.0, 0.01, 0.3, 4, np.zeros(2)), 0.3**2 * 0.04)
    f, eps, n = pulse(2), 0.01, 20_000
    s0, tau, m = 0.23, 0.45, 3
    x = simulate(f, Z, 1.0, tau, eps, np.full(n, s0), m, np.random.default_rng(0), steps=100)[-1]
    x = x + f(x)  # just after the pulse
    mean, slope = lift(f, tau, m, s0)
    d = np.mod(x - mean + 0.5, 1.0) - 0.5
    want = float(variance(f, Z, 1.0, tau, eps, m, np.array(s0)))
    assert abs(d.mean()) < 5 * np.sqrt(want / n) + 5 * eps**2
    assert d.var() == pytest.approx(want, rel=0.06)


def test_time_units_cancel():
    a = stochastic_matrix(pulse(2), Z, 1.0, 0.5, 0.1, 1, 60)
    b = stochastic_matrix(pulse(2), Z, 60.0, 0.5 / 60, 0.1 * np.sqrt(60), 1, 60)  # seconds instead of cycles
    assert np.allclose(a, b)


def test_matrix_is_stochastic_and_powers_reach_the_steady_state():
    P = stochastic_matrix(pulse(2), Z, 1.0, 0.5, 0.15, 1, 200)
    assert np.allclose(P.sum(0), 1) and P.min() >= 0
    v = steady_state(P)
    start = np.zeros(200)
    start[17] = 200.0
    assert np.allclose(np.linalg.matrix_power(P, 4000) @ start, v, atol=1e-6)
    assert v.min() > -1e-12 and v.mean() == pytest.approx(1)


def test_no_pulses_ends_uniform():
    assert np.allclose(steady_state(stochastic_matrix(NONE, one, 1.0, 0.37, 0.2, 1, 100)), 1.0)


@pytest.mark.parametrize("m", [2, 3])
def test_clusters_even_out_as_noise_falls(m):
    """The shape of the main theoretical result: shares go to 1/m, and settling slows, as eps falls."""
    f = pulse(m)
    edges = locking(f, 1.0 / m, m).unstable
    worst, slow = [], []
    for eps in (0.16, 0.08, 0.04):
        P = stochastic_matrix(f, Z, 1.0, 1.0 / m, eps, 1, 400)
        worst.append(np.abs(cluster_masses(steady_state(P), edges) - 1.0 / m).max())
        slow.append(settling(P))
    assert worst[0] > worst[1] > worst[2] and worst[2] < 0.01
    assert slow[0] < slow[1] < slow[2] <= 1 + 1e-9


def test_steady_state_matches_a_simulated_population():
    """Eq. 24 follows the noise through a pulse to leading order in eps, so the gap to a simulation has to close as eps falls.
    Applying the pulse exactly to each phase has to match the simulation better at the same noise."""
    f, tau, M, s = pulse(2), 0.5, 400, bin_centres(400)
    kicked = s + f(s)
    theory, exact = [], []
    for eps, settle in ((0.12, 80), (0.03, 390)):
        x = simulate(f, Z, 1.0, tau, eps, np.random.default_rng(1).random(4000), settle + 100, np.random.default_rng(2),
                     steps=40)[settle:]
        got = np.histogram(x, bins=20, range=(0, 1))[0] / x.size * 20
        first_order = density_before_pulse(steady_state(stochastic_matrix(f, Z, 1.0, tau, eps, 1, M)), Z, 1.0, tau, eps)
        full = steady_state(_columns(kicked + tau, variance(NONE, Z, 1.0, tau, eps, 1, kicked)))
        for gaps, v in ((theory, first_order), (exact, full)):
            gaps.append(np.abs(got - v.reshape(20, 20).mean(1)).mean())
    assert max(exact) < 0.05
    assert exact[0] < theory[0] / 2 and theory[1] < theory[0] / 2


def test_lyapunov_is_the_mean_log_slope():
    b, M = 0.5, 400
    f = pulse(1, a=b, b=0.0)
    # uniform density: the integral of log(1 + b cos) is log((1 + sqrt(1 - b^2)) / 2)
    assert lyapunov(np.ones(M), f) == pytest.approx(np.log((1 + np.sqrt(1 - b * b)) / 2), abs=1e-9)
    locked = density_before_pulse(steady_state(stochastic_matrix(pulse(2), Z, 1.0, 0.5, 0.05, 1, M)), Z, 1.0, 0.5, 0.05)
    assert lyapunov(locked, pulse(2)) < 0


def test_masses_go_round_the_circle():
    v = np.where(bin_centres(100) < 0.5, 1.5, 0.5)
    assert np.allclose(cluster_masses(v, [0.75, 0.25]), [0.375 + 0.125, 0.125 + 0.375])


def test_small_common_input_keeps_two_clusters():
    """Eqs. 41-43: a zero-mean periodic input averages out when it is slow to add up against the pulses."""
    f, tau = pulse(2), 0.5
    x = simulate(f, Z, 1.0, tau, 0.05, np.full(1000, 0.3), 200, np.random.default_rng(3), steps=30,
                 common_input=lambda t: 0.02 * np.sin(2 * np.pi * 0.93 * t))
    near = locking(f, tau, 2).stable + tau
    d = np.min([np.abs(np.mod(x[-1] - p + 0.5, 1.0) - 0.5) for p in near], axis=0)
    assert np.mean(d < 0.15) > 0.95
