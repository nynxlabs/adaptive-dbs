"""On-off and delayed-feedback pulsatile DBS (Popovych & Tass 2019): the control law on made-up
signals, and its pairing with the network."""
import numpy as np
import pytest

from adapters.interface import Observation, SignalNeed, SignalSpec
from adapters.pairing import Adapter
from controllers.parkinsons.popovych2019 import LocalMaximumSwitch, PulsatileFeedback
from plants.parkinsons.popovych2019 import Popovych2019Plant

P, RATE = 1 / 130, 13000.0
SPEC = {"x": SignalSpec("x", "1", RATE)}


def drive(ctl, x):
    """Feed x (one sample per 1/13 ms) period by period; the commands, one per pulse."""
    out = [ctl.act(Observation(0.0, 0.0, {"x": np.zeros(0)}, SPEC))]
    for i in range(len(x) // 100):
        out.append(ctl.act(Observation(i * P, (i + 1) * P, {"x": x[i * 100:(i + 1) * 100]}, SPEC)))
    return out


def make(**kw):
    kw = {"signal": "constant", "control_period_s": P, "ramp_s": 0.0, **kw}
    return PulsatileFeedback(SignalNeed("x", "1", RATE), kw.pop("K", 2.0), **kw)


def tone(amp, seconds):
    return amp * np.sin(2 * np.pi * np.arange(1, int(seconds * RATE) + 1) / RATE / 0.1)


def test_switch_reads_maxima_not_samples():
    s = LocalMaximumSwitch(1.0, 0.5)
    assert not s.update(np.array([0.0, 2.0]))         # still rising: no maximum yet
    assert s.update(np.array([1.9]))                  # the maximum was 2.0, one sample ago
    assert s.update(np.array([0.1, 0.7, 0.1]))        # 0.7 lies between the thresholds: hold
    assert not s.update(np.array([0.4, 0.1]))
    with pytest.raises(ValueError):
        LocalMaximumSwitch(0.5, 1.0)


def test_switch_does_not_depend_on_how_the_signal_is_cut():
    x = np.random.default_rng(0).standard_normal(1000).cumsum() * 0.05
    whole = LocalMaximumSwitch(0.3, 0.1)
    whole.update(x)
    parts = LocalMaximumSwitch(0.3, 0.1)
    for c in np.array_split(x, 137):
        parts.update(c)
    assert whole.on == parts.on


def test_constant_with_ramp():
    a = np.array([c.amplitude for c in drive(make(t_start_s=0.5, ramp_s=1.0), tone(1, 2))])
    t = np.arange(len(a)) * P
    np.testing.assert_allclose(a, 2 * np.clip(t - 0.5, 0, 1), atol=1e-12)


def test_ldf_is_the_delayed_difference():
    x = np.random.default_rng(1).standard_normal(13000)
    cmds = drive(make(K=10.0, signal="ldf", tau_s=0.06), x)
    for n in (8, 9, 50, 130):                          # x(t_n) is sample 100 n, tau is 780 samples
        assert cmds[n].amplitude == pytest.approx(10 * (x[100 * n - 1 - 780] - x[100 * n - 1]))
    assert cmds[7].amplitude == 0                      # 700 samples: the delayed one isn't there yet


def test_ldf_amount_is_the_time_average_of_abs_s():
    x = tone(0.02, 3)
    c = make(K=10.0, signal="ldf", tau_s=0.05)         # half the tone's period: S = -2 K x
    drive(c, x)
    late = [m for t, _, m in c.log if 1.0 <= t < 2.0]
    assert np.mean(late) == pytest.approx(10 * 2 * 0.02 * 2 / np.pi, rel=1e-2)


def test_adaptive_switches_on_and_off_and_logs_it():
    x = np.concatenate([tone(0.02, 1), tone(0.012, 1), tone(0.004, 1)])
    c = make(thresholds=(0.016, 0.008))
    on = np.array([cmd.on for cmd in drive(c, x)])
    t = np.arange(len(on)) * P
    assert on[(t > 0.05) & (t < 2.0)].all()            # 0.012 is between the thresholds: still on
    assert not on[t > 2.1].any() and not on[0]
    logged = np.array([m for _, _, m in c.log])
    assert np.mean(logged) == pytest.approx(2 * on[:-1].mean())      # amount = K x time on


def test_adaptive_waits_for_the_start():
    on = [cmd.on for cmd in drive(make(thresholds=(0.016, 0.008), t_start_s=1.0), tone(0.02, 2))]
    t = np.arange(len(on)) * P
    first = t[np.flatnonzero(on)[0]]
    assert 1.0 < first < 1.12                          # the first maximum after the start


def test_ramp_at_every_onset():
    x = np.concatenate([tone(0.02, 1), tone(0.004, 1), tone(0.02, 1)])
    for mode, restarts in (("start", False), ("every_onset", True)):
        a = np.array([c.amplitude for c in drive(make(thresholds=(0.016, 0.008), ramp_s=0.5, ramp_at=mode), x)])
        t = np.arange(len(a)) * P
        second = a[(t > 2.05) & (t < 2.2)]
        assert (second.max() < 1.0) == restarts


def test_required_and_refused_settings():
    for kw in ({"signal": "ldf"}, {"tau_s": 0.06}, {"signal": "other"}, {"ramp_s": -1}):
        with pytest.raises(ValueError):
            make(**kw)


def test_pairs_with_the_network_and_runs():
    plant = Popovych2019Plant(seed=0)
    need = SignalNeed("stn_lfp_filtered", "1", RATE)
    c = PulsatileFeedback(need, 10.0, signal="ldf", tau_s=0.06, control_period_s=P, ramp_s=0.0, t_start_s=0.1)
    tr = Adapter(c, plant).run(26 * P, seed=0)
    x = tr.signal("stn_lfp_filtered")
    assert len(x) == 2600 and len(c.log) == 26
    a = np.array([r.command.amplitude for r in tr.records])
    assert a[20] == pytest.approx(10 * (x[2000 - 1 - 780] - x[2000 - 1]))
    assert (a[:13] == 0).all()
