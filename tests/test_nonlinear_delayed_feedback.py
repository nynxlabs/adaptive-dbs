"""LDF, NDF and the self-calibrating LDF of Popovych et al. 2017 against their equations."""
import numpy as np
import pytest

from adapters.interface import Observation, SignalNeed, SignalSpec
from controllers.parkinsons.popovych2017pulsatile import Calibration, DelayedFeedback, DelayLine

RATE = 13000.0
BLOCK = 100
P = BLOCK / RATE
NEED = SignalNeed("x", "1", RATE)
SPEC = {"x": SignalSpec("x", "1", RATE)}


def drive(c, x):
    """Commands per period; command i is decided at the end of block i - 1."""
    out = [c.act(Observation(0, 0, {"x": np.zeros(0)}, SPEC))]
    for i in range(len(x) // BLOCK):
        out.append(c.act(Observation(i * P, (i + 1) * P, {"x": x[i * BLOCK:(i + 1) * BLOCK]}, SPEC)))
    return out


def make(**kw):
    return DelayedFeedback(NEED, kw.pop("K", 20.0), **{
        "law": "ldf", "tau_s": 0.095, "period_s": 0.11, "control_period_s": P, "t_start_s": 0.5, **kw})


def signal(seconds=3.0):
    t = np.arange(1, int(seconds * RATE) + 1) / RATE
    return t, lambda s: 0.03 * np.sin(2 * np.pi * s / 0.11) + 0.004 * np.cos(2 * np.pi * s / 0.043)


def test_delay_line_reads_between_samples_and_survives_wrapping():
    d = DelayLine(50)
    for i in range(400):
        d.push(np.arange(i * 7, (i + 1) * 7, dtype=float))
        if i > 10:
            assert np.allclose(d.last(7, 12.0), np.arange(i * 7, (i + 1) * 7) - 12)
            assert np.allclose(d.last(3, 41.25), np.arange((i + 1) * 7 - 3, (i + 1) * 7) - 41.25)
    with pytest.raises(ValueError):
        DelayLine(50).last(1, 0.0)


@pytest.mark.parametrize("law,K", [("ldf", 20.0), ("ndf", 5e4)])
def test_commands_follow_the_equations(law, K):
    t, x = signal()
    c = make(law=law, K=K)
    cmds = drive(c, x(t))
    now = np.arange(len(cmds)) * P
    X, Y = x(now), x(now - 0.11 / 4)
    if law == "ldf":
        want = K * (x(now - 0.095) - X)
    else:                                           # Re[K Z^2 conj(Z(t - tau))]
        want = np.real(K * (X + 1j * Y) ** 2 * np.conj(x(now - 0.095) + 1j * x(now - 0.095 - 0.11 / 4)))
    on = now >= 0.5 - 1e-9
    got = np.array([q.amplitude for q in cmds])
    assert (got[~on] == 0).all() and not any(q.on for q, o in zip(cmds, on) if not o)
    np.testing.assert_allclose(got[on], want[on], atol=1e-4 * np.abs(want).max())
    assert np.abs(want[on]).max() > 0.01
    late = [v for s, v in c.log if s >= 0.5]
    assert np.mean(late) == pytest.approx(np.abs(want[on]).mean(), rel=0.03)
    assert all(v == 0 for s, v in c.log if s < 0.49)


def test_calibration_rates_and_amplitude():
    q = Calibration()
    assert q.rates(0.0) == (0.0, 0.0)
    k, tau = q.rates(0.05)                           # far over both cutoffs: factors 2 and 2 x 2
    assert k == pytest.approx(7.5e-6 * 0.05 * 2) and tau == pytest.approx(5e-4 * 0.05 * 4, rel=1e-6)
    k, tau = q.rates(0.015)                          # over X1, under X2: K grows, tau nearly stops
    assert k == pytest.approx(7.5e-6 * 0.015 * 2) and tau < 1e-4 * 5e-4
    c = make(K=0.0, tau_s=0.0, calibration=q, t_start_s=1.0)
    t = np.arange(1, int(60 * RATE) + 1) / RATE
    drive(c, 0.03 * np.sin(2 * np.pi * t / 0.11))
    amp = np.array([p[3] for p in c.path if p[0] > 20])
    assert np.allclose(amp, 0.03, rtol=0.1)          # Eq. (8): X is the sine's amplitude
    assert c.K == pytest.approx(59e3 * q.rates(0.03)[0], rel=0.1)
    assert 1000 * c.tau_s == pytest.approx(59e3 * q.rates(0.03)[1], rel=0.25)


def test_settings_that_are_refused():
    for kw in ({"law": "x"}, {"tau_s": 0.0}, {"tau_s": 0.5}, {"period_s": 0.0}, {"law": "ndf", "calibration": Calibration()}):
        with pytest.raises(ValueError):
            make(**kw)


# ---------------------------------------------------------------- panel arithmetic


def test_panel_measures(monkeypatch):
    from adapters import popovych2017pulsatile_panels as pp

    K = np.array([1e4, 1e5, 1e6, 1e7])
    r = 0.6 * (K / 1e4) ** -0.3
    assert pp.exponent(K, r, r, 0.35) == pytest.approx(-0.3)
    assert np.isnan(pp.exponent(K, r, r, 0.1))
    assert np.isnan(pp.exponent(np.append(K, 1e8), np.append(r, 0.01), np.append(r, np.nan), 0.35))    # a K without <R>
    assert pp.longest_run(np.array([1, 0, 1, 1, 0, 1, 1], bool)).tolist() == [0, 0, 1, 1, 0, 0, 0]
    assert not pp.longest_run(np.zeros(3, bool)).any()
    assert pp.amount_at(np.array([0.4, 0.1]), np.array([1.0, 4.0]), 0.2) == pytest.approx(2.0)
    assert np.isnan(pp.amount_at(np.array([0.4, 0.3]), np.array([1.0, 4.0]), 0.2))

    def fake(config, seed, conds):
        base = {k: 0.0 for k in pp.MEASURES} | {"R_other_silences": {}}
        rs = {"s": {10: 0.1, 20: 0.2, 30: 0.6}, "w": {10: 0.1, 20: 0.4, 30: 0.9}, "u": {10: np.nan, 20: 0.5, 30: 0.5}}
        return {c["name"]: [{**base, "R": rs[c["name"][0]][c["tau_ms"]]}] for c in conds}

    monkeypatch.setattr(pp, "run_conditions", fake)
    cfg = {"tau_values_ms": [10, 20, 30], "levels": [0.35], "region_level": 0.25, "not_enhanced_max": 0.26,
           "sweeps": [{"name": n} for n in "swu"], "differences": [["s", "w"], ["s", "u"]], "largest": {"g": ["u", "s"]},
           "carry_over": [["s", "w", "all"]]}
    out = pp.regions(cfg, 0)
    f = dict(zip(out["features"]["x"], out["features"]["y"]))
    assert f["s.share_under_0.35"] == pytest.approx(2 / 3) and f["u.undefined"] == pytest.approx(1 / 3)
    assert f["diff.s.w.under_0.35"] == pytest.approx(1 / 3) and f["largest.g.under_0.35"] == pytest.approx(2 / 3)
    assert f["carry.s.w"] == 0.5
    assert f["diff.s.u.under_0.35"] == pytest.approx(1 / 3)          # the delay without <R> counts for u, not against it
