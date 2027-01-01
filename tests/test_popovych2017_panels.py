"""The panel runner of Popovych et al. 2017: schedules, fits, and one very short run through the real network."""
import numpy as np
import pytest

from adapters import popovych2017_panels as pp
from adapters import run_pool

CFG = {"spinup_s": 0.2, "t_stim_s": 0.2, "networks": 1, "min_silence_ms": 30.0, "other_silences_ms": [25.0],
       "continuation": {"step_s": 0.5, "skip_s": 0.1}}


def test_plan_ramp_step_and_continuation():
    c = {"t_stim_s": 20.0, "continuation": {"step_s": 100.0, "skip_s": 30.0}}
    p = pp.plan({"K": 10.0, "ramp_s": 130.0, "t_from_s": 150.0, "t_end_s": 300.0}, c)
    assert p["points"] == [[20.0, 0.0], [150.0, 10.0]] and not p["hold"] and p["windows"] == [[10.0, 150.0, 300.0]]
    p = pp.plan({"continuation": {"K": [1.0, 2.0]}}, c)
    assert p["points"] == [[20.0, 1.0], [120.0, 2.0]] and p["hold"] and p["t_end_s"] == 220.0
    assert p["windows"] == [[1.0, 50.0, 120.0], [2.0, 150.0, 220.0]]


def test_slope_and_jump():
    K = np.logspace(4, 8, 9)
    assert pp.slope(K, 3 * K**-0.31, 1e5, 1e8) == pytest.approx(-0.31)
    assert np.isnan(pp.slope(K, K, 1e4, 2e4))                      # too few points
    assert pp.jump(np.array([10, 30, 42, 50.0]), np.array([0.4, 0.2, 0.17, 0.6])) == pytest.approx((42, 0.17, 0.43))
    assert np.isnan(pp.jump(np.array([1, 2.0]), np.array([0.1, np.nan]))[0])


def test_jumps_are_found_per_network_not_on_the_average(monkeypatch):
    K = [30.0, 34.0, 38.0, 42.0, 46.0, 50.0]
    keys = ("amount", "lfp_abs", "phase_coverage", "wave_share")

    def net(at):                                                    # falls to 0.17 at its own K, then jumps by 0.25
        return [{"K": k, "R": 0.42 if k > at else 0.17 + 0.01 * (at - k) / 4, **dict.fromkeys(keys, 1.0)} for k in K]

    monkeypatch.setattr(pp, "run_conditions", lambda c, s: {"a": [net(38.0), net(42.0), net(46.0)]})
    out = pp.gain({"conditions": [{"name": "a"}]}, 0)
    f = dict(zip(out["features"]["x"], out["features"]["y"]))
    assert (f["a.jump_K"], f["a.R_before_jump"], f["a.jump_size"]) == pytest.approx((42, 0.17, 0.25))
    assert f["a.net2.jump_K"] == 46 and out["R_a_net0"]["y"][3] == 0.42


def test_short_runs_through_the_network_and_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("POPOVYCH2017_CACHE", str(tmp_path))
    ndf = {"name": "ndf", "network": "WEAK", "signal": "ndf", "tau_ms": 50.0, "gap_ms": 5.0,
           "continuation": {"K": [1e5, 1e6]}, "fit": [1e5, 1e6]}
    first = pp.gain({**CFG, "conditions": [ndf]}, 0)
    f = dict(zip(first["features"]["x"], first["features"]["y"]))
    assert f["ndf@1e+06.amount"] > 0 and f["ndf@100000.lfp_abs"] > 0
    monkeypatch.setattr(run_pool, "ProcessPoolExecutor", None)      # a second call only reads the cache
    assert pp.gain({**CFG, "conditions": [ndf]}, 0)["amount_ndf"] == first["amount_ndf"]
