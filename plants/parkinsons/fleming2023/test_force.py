"""The force stage against Eq. (11)-(12) and the values in §2.3.3."""
import math

import numpy as np
import pytest

from plants.parkinsons.fleming2023 import force_gain, muscle_force, twitch, unit_properties


def test_units_run_between_the_papers_bounds():
    T, P = unit_properties()
    assert len(T) == len(P) == 100
    assert (T[0], T[-1], P[0], P[-1]) == pytest.approx((90.0, 30.4, 1.0, 95.5))
    assert np.allclose(np.diff(np.log(T)), np.log(30.4 / 90) / 99)  # exponential in the index
    assert np.allclose(np.diff(np.log(P)), np.log(95.5) / 99)


def test_a_twitch_peaks_at_its_contraction_time():
    t = np.arange(0, 400, 0.1)
    f = twitch(t, 50.0, 7.0)
    assert f.max() == pytest.approx(7.0) and t[f.argmax()] == pytest.approx(50.0)
    assert twitch(-1.0, 50.0, 7.0) == 0


def test_gain_follows_equation_12():
    assert force_gain(np.inf, 50.0) == 1
    assert force_gain(140.0, 50.0) == 1  # slow firing
    assert force_gain(115.0, 50.0) == pytest.approx(2.3 * (1 - math.exp(-2 / 2.3 ** 3)))
    assert force_gain(100.0, 50.0) == pytest.approx(2 * (1 - math.exp(-0.25)))
    assert force_gain(50.0, 50.0) == pytest.approx(1 - math.exp(-2))
    with pytest.raises(ValueError):
        force_gain(0.0, 50.0)


def test_force_sums_twitches_with_each_spikes_own_gain():
    T, P = unit_properties()
    spikes = [np.array([])] * 100
    spikes[0], spikes[99] = np.array([10.0]), np.array([5.0, 35.4])  # an interval of exactly T_100
    t = np.arange(0, 300, 0.5)
    want = (twitch(t - 10, T[0], P[0]) + twitch(t - 5, T[99], P[99])
            + (1 - math.exp(-2)) * twitch(t - 35.4, T[99], P[99]))
    assert np.allclose(muscle_force(spikes, t), want, atol=1e-5)


def test_a_pool_of_one_is_the_first_unit():
    t = np.arange(0, 300, 0.5)
    assert np.allclose(muscle_force([np.array([0.0])], t), twitch(t, 90.0, 1.0), atol=1e-6)


def test_steady_firing_gives_the_closed_form_mean():
    # one twitch's area is e P T, so the mean force is e P T g / interval
    T, P = unit_properties()
    spikes = [np.array([])] * 100
    spikes[49] = np.arange(0, 5000, 80.0)
    t = np.arange(3200, 4000, 0.1)  # ten whole intervals, long after the start
    want = math.e * P[49] * T[49] * float(force_gain(80.0, T[49])) / 80.0
    assert muscle_force(spikes, t).mean() == pytest.approx(want, rel=1e-4)
