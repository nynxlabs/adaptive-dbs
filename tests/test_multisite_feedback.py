"""Multisite linear delayed feedback (Popovych & Tass 2018): the law, and one very short run of its panels."""
import numpy as np
import pytest

from adapters import popovych2018_panels as pp
from adapters import run_pool
from controllers.parkinsons.popovych2018 import MultisiteFeedback


def drive(law, x):
    law.reset()
    return np.array([law.update(v) for v in x])


def test_direct_signals_are_the_delayed_lfp_with_two_reversed():
    x = np.random.default_rng(0).standard_normal(4000)
    s = drive(MultisiteFeedback(72.0, differential=False, rate_hz=13000.0), x)      # delays 99 and 81 ms
    t = 3000
    assert s[t] == pytest.approx([x[t - 1287], x[t - 1053], -x[t - 1287], -x[t - 1053]])
    assert (s[:1287] == 0).all()


def test_differential_signals_subtract_the_present():
    x = np.random.default_rng(1).standard_normal(4000)
    s = drive(MultisiteFeedback(90.0, differential=True, rate_hz=13000.0), x)       # 123.75 ms: 1608.75 samples
    t = 3000
    old = 0.25 * x[t - 1608] + 0.75 * x[t - 1609]
    assert s[t, 0] == pytest.approx(old - x[t]) and s[t, 2] == pytest.approx(-old - x[t])


def test_at_tau_equal_to_the_period_neighbouring_sites_are_a_quarter_period_apart():
    T = 104.0
    t = np.arange(0, 1000, 1 / 13)
    s = drive(MultisiteFeedback(T, differential=False, rate_hz=13000.0), np.cos(2 * np.pi * t / T))
    lag = np.array([np.angle((s[-2704:, i] * np.exp(-2j * np.pi * t[-2704:] / T)).sum()) for i in range(4)])
    steps = np.mod(np.diff(np.append(lag, lag[0])), 2 * np.pi) / (2 * np.pi)
    assert steps == pytest.approx([0.25] * 4, abs=1e-3)


def test_short_panel_run(tmp_path, monkeypatch):
    monkeypatch.setenv("POPOVYCH2018_CACHE", str(tmp_path))
    cfg = {"spinup_s": 0.2, "t_stim_s": 0.2, "t_from_s": 0.5, "t_end_s": 1.5, "networks": 1, "min_silence_ms": 30.0,
           "other_silences_ms": [25.0], "conditions": [
               {"name": "off", "network": "WEAK", "K": 0.0},
               {"name": "on", "network": "IRREGULAR", "K": 10.0, "tau_ms": 72.0, "differential": True}]}
    out = pp.conditions(cfg, 0)
    f = dict(zip(out["features"]["x"], out["features"]["y"]))
    assert f["on.amount"] > 0 and f["off.amount"] == 0 and 0 <= f["off.R1"] <= 1 and f["off.burst_hz"] > 0
    monkeypatch.setattr(run_pool, "ProcessPoolExecutor", None)                      # now it only reads the cache
    assert pp.conditions(cfg, 0) == out
