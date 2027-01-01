"""Pulsatile delayed feedback with a scheduled gain (Popovych et al. 2017): the law on made-up signals."""
import numpy as np
import pytest

from adapters.interface import Observation, SignalNeed, SignalSpec
from controllers.parkinsons.popovych2017 import Schedule, ScheduledFeedback

P, RATE = 1 / 130, 13000.0
SPEC = {"x": SignalSpec("x", "1", RATE)}


def drive(ctl, x):
    out = [ctl.act(Observation(0.0, 0.0, {"x": np.zeros(0)}, SPEC))]
    for i in range(len(x) // 100):
        out.append(ctl.act(Observation(i * P, (i + 1) * P, {"x": x[i * 100:(i + 1) * 100]}, SPEC)))
    return np.array([c.amplitude for c in out])


def make(K=1.0, points=None, hold=True, **kw):
    return ScheduledFeedback(SignalNeed("x", "1", RATE), Schedule(points or [(0.0, K)], hold), control_period_s=P, **kw)


def test_schedule_steps_and_ramps():
    pts = [(1.0, 0.0), (3.0, 10.0), (4.0, 20.0)]
    step, line = Schedule(pts, True), Schedule(pts, False)
    assert [step(t) for t in (0, 1, 2.9, 3, 5)] == [0, 0, 0, 10, 20]
    assert [line(t) for t in (0, 2, 3.5, 9)] == pytest.approx([0, 5, 15, 20])
    with pytest.raises(ValueError):
        Schedule([(1.0, 1.0), (1.0, 2.0)], True)


def test_ldf_is_the_delayed_difference():
    x = np.random.default_rng(1).standard_normal(13000)
    a = drive(make(10.0, signal="ldf", tau_s=0.07), x)
    for n in (10, 50, 130):                             # x(t_n) is sample 100 n, tau is 910 samples
        assert a[n] == pytest.approx(10 * (x[100 * n - 911] - x[100 * n - 1]))
    assert a[9] == 0                                    # 900 samples: the delayed one isn't there yet


def test_ndf_is_the_real_part_of_z_squared_times_delayed_conjugate():
    # Eq. 7 against its complex form S_z = K Z^2 Z*(t - tau), Z = x + i x(t - T/4), T/4 = 25 ms = 325 samples
    x = np.random.default_rng(2).standard_normal(13000)
    a = drive(make(3.0, signal="ndf", tau_s=0.15, period_s=0.1), x)
    i = 100 * 60 - 1
    z = x + 1j * np.roll(x, 325)
    assert a[60] == pytest.approx(3 * (z[i] ** 2 * np.conj(z[i - 1950])).real)
    assert a[22] == 0 and a[23] != 0                    # needs tau + T/4 = 2275 samples


def test_ndf_on_a_tone_at_the_period_has_the_closed_form():
    # x = A cos(wt), y = A sin(wt): S = K A^3 cos(wt + w tau); T = 110 ms puts T/4 between samples
    A, T, tau, w = 0.02, 0.110, 0.15, 2 * np.pi / 0.110
    t = np.arange(1, 13001) / RATE
    c = make(5e4, signal="ndf", tau_s=tau, period_s=T)
    a = drive(c, A * np.cos(w * t))
    tn = np.arange(len(a)) * P
    late = tn > 0.3
    np.testing.assert_allclose(a[late], 5e4 * A**3 * np.cos(w * (tn + tau))[late], atol=2e-5)
    amt = np.array([m for s, _, m in c.log if 0.3 <= s < 0.3 + 6 * T])
    assert amt.mean() == pytest.approx(5e4 * A**3 * 2 / np.pi, rel=0.03)


def test_constant_logs_k_as_the_amount():
    c = make(points=[(0.2, 0.0), (0.4, 2.1)], hold=False, signal="constant")
    a = drive(c, np.zeros(13000))
    assert a[0] == 0 and a[-1] == 2.1 and a[39] == pytest.approx(2.1 * (0.3 - 0.2) / 0.2)
    assert c.log[-1][1:] == (2.1, 2.1)


def test_settings_that_do_not_fit_the_signal_are_refused():
    for kw in ({"signal": "ldf"}, {"signal": "ndf", "tau_s": 0.1}, {"signal": "constant", "tau_s": 0.1},
               {"signal": "ldf", "tau_s": 0.1, "period_s": 0.1}, {"signal": "ldf", "tau_s": -1.0}):
        with pytest.raises(ValueError):
            make(**kw)
