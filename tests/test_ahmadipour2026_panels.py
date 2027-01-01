"""The Ahmadipour 2026 panel runner on a twentieth of the network for 2.6 s: names, caching and
arithmetic. Never a result."""
import numpy as np
import pytest

from adapters import ahmadipour2026_panels as ap

BASE = {"networks": 2, "scale": 0.05, "t_onset_s": 0.1, "t_from_s": 0.5, "t_end_s": 2.6}
HEALTHY = {"network": {"dd": 0.166}}


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AHMADIPOUR_CACHE", str(tmp_path))
    monkeypatch.setenv("SCRUFF_PROGRESS", str(tmp_path / "progress"))
    monkeypatch.setenv("RL_DBS_WORKERS", "1")


def _features(out):
    return dict(zip(out["features"]["x"], out["features"]["y"]))


def test_conditions_and_cache(tmp_path, monkeypatch):
    cfg = {**BASE, "conditions": [{"name": "pd"}, {"name": "dbs", "fraction": 0.4, "interval_ms": 7.0}],
           "compare": [["pd", "dbs"]]}
    f = _features(ap.conditions(cfg, 0))
    assert f["dbs/pd.rate.D2"] == pytest.approx(f["dbs.rate.D2"] / f["pd.rate.D2"])
    assert len(list(tmp_path.glob("*.json"))) == 4
    monkeypatch.setattr(ap, "simulate", lambda task: pytest.fail("the cache was ignored"))
    assert _features(ap.conditions(cfg, 0)) == pytest.approx(f, nan_ok=True)


def _fake(task):
    """Beta falls linearly with the fraction, faster at 60 Hz; no network is run."""
    c = task["condition"]
    v = c.get("fraction", 0.0)
    healthy = c.get("network", {}).get("dd") == 0.166
    beta = 1.0 if healthy else 5.0 - 10.0 * v * (2.0 if c.get("frequency_hz") == 60.0 else 1.0)
    keys = ["rate.STN", "rate.D2", "beta.D2", "plv2", "plv4", "mean_frequency.STN", "mean_frequency.D2"]
    return {"beta.STN": beta, "d2_d1": 0.4 if healthy else 1.45 - 2 * v, **dict.fromkeys(keys, beta)}


def test_sweep_thresholds(monkeypatch):
    monkeypatch.setattr(ap, "simulate", _fake)
    cfg = {**BASE, "healthy": HEALTHY, "fractions": [0.1, 0.2, 0.3, 0.4, 0.5],
           "sweeps": [{"name": "dbs", "interval_ms": 7.0}]}
    out = ap.sweeps(cfg, 0)
    f = _features(out)
    assert f["dbs.threshold.beta.STN"] == 0.4 and f["dbs.trend.beta.STN"] == pytest.approx(-1)
    assert out["dbs_beta.STN"]["y"] == pytest.approx([5, 4, 3, 2, 1, 0])
    f = _features(ap.sweeps({**cfg, "fractions": [0.1, 0.2]}, 0))
    assert f["dbs.threshold.beta.STN"] == pytest.approx(0.3)       # never reached: one step past the last


def test_freq_map_boundaries(monkeypatch):
    monkeypatch.setattr(ap, "simulate", _fake)
    cfg = {**BASE, "healthy": HEALTHY, "fractions": [0.1, 0.2, 0.3, 0.4, 0.5], "frequencies_hz": [60, 100, 140]}
    out = ap.freq_map(cfg, 0)
    f = _features(out)
    assert out["beta_boundary"]["y"] == [0.2, 0.4, 0.4]
    assert f["boundary.mid-low"] == pytest.approx(0.2) and f["boundary.mid-high"] == pytest.approx(0)
    assert out["ratio_boundary"]["y"] == [0.3, 0.3, 0.3] and f["rebalancing_below_beta"] == pytest.approx(2 / 3)


def test_unstimulated_runs_are_shared():
    a = ap._condition({"name": "x", "fraction": 0.0, "interval_ms": 7.0, "network": {"dd": 0.3}})
    assert a == ap._condition({"name": "y", "network": {"dd": 0.3}}) == {"network": {"dd": 0.3}}
    assert ap._condition({"name": "pd", "network": {"dd": 0.5}}) == {}
    b = ap._condition({"name": "z", "fraction": 0.4, "interval_ms": 7.0, "network": {"dd": 0.5, "stp_onto": []}})
    assert b == {"fraction": 0.4, "interval_ms": 7.0, "network": {"stp_onto": []}}


def test_synapses():
    f = _features(ap.synapses({"train_ms": 500.0, "interval_ms": 7.0, "settle_within": 0.05}, 0))
    assert all(np.isfinite(v) for v in f.values())
