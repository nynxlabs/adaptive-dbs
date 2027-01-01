"""The delayed-feedback loop of Dovzhenok et al. 2013 against its equations."""
import numpy as np
import pytest

from controllers.parkinsons.dovzhenok2013.delayed_feedback import DampedOscillatorFilter, DelayedFeedback

W = 2 * np.pi / 100.0


def loop(**kw):
    return DelayedFeedback(**({"period_ms": 100.0, "tau_s_ms": 50.0, "C1": 0.04, "K_f": 45.0, "dt_ms": 0.5} | kw))


def test_filter_solves_its_equation():
    """At w the response to sin(w t) is -cos(w t)/w^2."""
    f = DampedOscillatorFilter(100.0, W, 0.5)
    t = 0.5 * np.arange(4000)
    x = np.array([f(np.array([np.sin(W * s)]))[0] for s in t])
    late = t > 1000
    np.testing.assert_allclose(x[late], -np.cos(W * t[late]) / W**2, atol=1e-3 / W**2)


def test_filter_steady_state_and_step_size():
    ends = []
    for dt in (0.5, 0.05):
        f = DampedOscillatorFilter(100.0, W, dt)
        ends.append([f(np.array([2.0]))[0] for _ in range(round(120 / dt) + 1)][-1])
    assert ends[0] == pytest.approx(ends[1], rel=1e-9)  # exact for a constant input
    f = DampedOscillatorFilter(100.0, W, 0.5)
    for _ in range(4000):
        x = f(np.array([2.0]))
    assert x[0] == pytest.approx(2.0 / W**2, rel=1e-6)


def test_current_is_the_bounded_difference_of_the_delayed_signal():
    c, rng = loop(), np.random.default_rng(0)
    seen = []
    g = DampedOscillatorFilter(100.0, W, 0.5)
    for n in range(500):
        now = c.current(0.0)
        X = rng.normal(size=(1, 10)) * 5
        if n >= 200:
            d = seen[n - 200] - seen[n - 100]  # x(t - tau_s - tau) - x(t - tau_s), 0.5 ms steps
            np.testing.assert_allclose(now, 2 * 45 * (1 / (1 + np.exp(-0.04 * d / 14)) - 0.5), rtol=1e-9, atol=1e-12)
        c.observe(X)
        seen.append(g(X).copy())
        if n >= 201:
            d = 0.5 * (seen[n - 200] + seen[n - 199] - seen[n - 100] - seen[n - 99])
            np.testing.assert_allclose(c.current(0.5), 90 * (1 / (1 + np.exp(-0.04 * d / 14)) - 0.5), rtol=1e-9, atol=1e-12)


def test_bounded_by_K_f_and_zero_without_signal():
    c = loop(K_f=np.array([[0.0], [35.0], [45.0]]))
    assert np.all(c.current(0.0) == 0)
    for n in range(600):
        c.observe(np.full((3, 10), 1e4 * np.sin(W * n * 0.5)))
        assert np.all(np.abs(c.current(0.5)) <= c.K_f)
    peak = np.abs(c.current(0.5)).max(-1)
    assert peak[0] == 0 and peak[1] > 0 and peak[2] / peak[1] == pytest.approx(45 / 35)


def test_a_period_of_twice_tau_doubles_and_any_other_repeat_cancels():
    """tau = T/2: an oscillation of period T comes back doubled, one of period T/2 not at all."""
    size = {}
    for period in (100.0, 50.0):
        c = loop()
        for n in range(4000):
            c.observe(np.array([np.sin(2 * np.pi * n * 0.5 / period)]))
            if n > 3000:
                size[period] = max(size.get(period, 0.0), abs(c.difference(0.5)[0]))
    assert size[100.0] == pytest.approx(2 / W**2, rel=1e-2) and size[50.0] < 1e-3 / W**2


def test_reset_and_bad_settings():
    c = loop()
    for _ in range(300):
        c.observe(np.ones((1, 10)))
    c.reset()
    assert np.all(c.current(0.0) == 0) and np.all(c.difference(0.5) == 0)
    for bad in ({"K_f": -1.0}, {"tau_s_ms": 0.0}, {"tau_s_ms": 50.2}):
        with pytest.raises(ValueError):
            loop(**bad)
    with pytest.raises(TypeError):
        DelayedFeedback(K_f=1.0, dt_ms=0.5)  # nothing from the paper is filled in for you
