"""The vulnerable-phase controller on made-up signals and a plant that isn't the paper's."""
import math

import numpy as np
import pytest

from adapters.interface import Observation, SignalNeed, SignalSpec
from controllers.parkinsons.rosenblum2020 import (
    Adaptation,
    PhaseDevice,
    VulnerablePhaseConfig,
    VulnerablePhaseController,
    charge_balanced,
    rectangular,
)

W, DT = 1.3, 0.01


def _controller(adapt=None, shape=None, **changes):
    settings = {"omega0": W, "alpha": 0.3 * W, "mu": 400.0, "theta0": 1.0, "eps": -0.2, "tolerance": 0.3, "a_max": 5.0,
                "start_s": 300.0} | changes
    return VulnerablePhaseController(VulnerablePhaseConfig(**settings, adapt=adapt),
                                     rectangular(0.05, 0.1, DT) if shape is None else shape,
                                     signal=SignalNeed("s", "mV"), amplitude_units="mA", control_period_s=DT)


def _drive(c, x):
    """Feeds the samples in and returns the commands."""
    spec = {"s": SignalSpec("s", "mV", 1 / DT)}
    return np.array([c.act(Observation((i - 1) * DT, i * DT, {"s": np.array([v])}, spec)).amplitude for i, v in enumerate(x)])


def test_phase_and_amplitude_of_a_cosine():
    d, t = PhaseDevice(W, 0.3 * W, 400.0, DT), np.arange(0, 600, DT)
    errors = []
    for s in t:
        d.update(2.0 * math.cos(W * s) + 0.3)
        errors.append((math.remainder(d.phase - W * s, 2 * math.pi), d.amplitude - 2.0))
    tail = np.abs(errors[-5000:])
    assert tail[:, 0].max() < 0.05 and tail[:, 1].max() < 0.1


def test_pulses_land_at_the_set_phase_with_the_right_sign():
    c, t = _controller(), np.arange(0, 400, DT)
    p = _drive(c, 2.0 * np.cos(W * t))
    assert not p[t < 300.0].any() and p[t > 301.0].any()
    for when, side, strength in c.fired:
        target = 1.0 if side == 1 else 1.0 + math.pi
        assert abs(math.remainder(W * when - target, 2 * math.pi)) < 0.3 + 0.06
        assert strength == pytest.approx(-0.4 * side, rel=0.05)
    starts = np.array([f[0] for f in c.fired])
    assert np.diff(starts).min() >= 0.15 - 1e-9
    assert {f[1] for f in c.fired} == {1, -1}


def test_strength_is_capped_and_one_side_can_be_left_out():
    c = _controller(a_max=0.1, both_sides=False)
    _drive(c, 2.0 * np.cos(W * np.arange(0, 400, DT)))
    assert {f[1] for f in c.fired} == {1} and {f[2] for f in c.fired} == {-0.1}


def test_tuning_follows_the_two_rules():
    k = Adaptation(k1=0.01, k2=500.0, k3=0.02, k4=5.0, stop_fraction=0.2, baseline_s=50.0)
    c, t = _controller(k, eps=0.0), np.arange(0, 420, DT)
    # the rhythm drops below the stopping level at t = 360
    _drive(c, np.where(t < 360.0, 2.0, 0.2) * np.cos(W * t))
    assert c.a_stop == pytest.approx(0.4, rel=0.05)
    theta0, eps = 1.0, 0.0
    for when, new_theta0, new_eps, m in c.updates:
        assert new_theta0 == pytest.approx(theta0 + 0.01 * m * (1 + math.tanh(500 * (m - c.a_stop))))
        assert new_eps == pytest.approx(eps - 0.02 * m / math.cosh(5 * eps))
        theta0, eps = new_theta0, new_eps
    gaps = np.diff([u[0] for u in c.updates])
    assert gaps[:8] == pytest.approx(2 * math.pi / W, rel=0.05)  # once per cycle
    late = [u[1] for u in c.updates if u[0] > 400.0]
    assert late[-1] == late[0]  # theta0 rests once the rhythm is weak


def test_reset_gives_the_same_run():
    x, c = 2.0 * np.cos(W * np.arange(0, 320, DT)), _controller()
    first = _drive(c, x)
    c.reset(0)
    np.testing.assert_array_equal(first, _drive(c, x))


def test_pulse_shapes():
    assert rectangular(0.2, 0.4, 0.1).tolist() == [1, 1, 0, 0, 0, 0]
    s = charge_balanced(0.2, 0.1, 0.1, delay_s=0.3, balance_s=2.0, pulses=2)
    assert s[:8].tolist() == [1, 1, 0, 1, 1, 0, 0, 0] and len(s) == 8 + 20 + 1
    assert s.sum() == pytest.approx(0.0) and s.min() == pytest.approx(-0.2)
    with pytest.raises(ValueError):
        rectangular(0.25, 0.4, 0.1)


def test_missing_or_wrong_settings_are_refused():
    with pytest.raises(TypeError):
        VulnerablePhaseConfig(omega0=1.0)
    with pytest.raises(ValueError):
        _controller(eps=0.1)
