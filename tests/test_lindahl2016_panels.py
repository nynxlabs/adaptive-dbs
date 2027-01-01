"""The Lindahl 2016 panel runners on a fiftieth of the network for a second or two: names, caching and
arithmetic. Never a result."""
import numpy as np
import pytest

from adapters import lindahl2016_panels as lp

BASE = {"networks": 1, "base": {"scale": 0.02}, "settle_s": 0.2, "record_s": 1.5, "cells": 40}


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LINDAHL_CACHE", str(tmp_path))
    monkeypatch.setenv("SCRUFF_PROGRESS", str(tmp_path / "progress"))
    monkeypatch.setenv("RL_DBS_WORKERS", "1")


def _features(out):
    return dict(zip(out["features"]["x"], out["features"]["y"]))


def test_conditions_and_cache(tmp_path, monkeypatch):
    cfg = {**BASE, "pairs": 20, "conditions": [{"name": "ctl"}, {"name": "les", "network": {"dop": 0.0}}],
           "compare": [["ctl", "les"]], "signs_from": "ctl", "signs": {"les": {"TA": "+/0", "STN": "-/+"}}}
    f = _features(lp.conditions(cfg, 0))
    assert f["les/ctl.rate.STN"] == pytest.approx(f["les.rate.STN"] / f["ctl.rate.STN"])
    assert 0 <= f["les/ctl.fano.raised"] <= 7 and f["signs.fano.scored"] == 2 and f["signs.oi.scored"] == 1
    assert f["signs.fano.plus_is_more"] == ((f["les.fano.TA"] > f["ctl.fano.TA"]) + (f["les.fano.STN"] < f["ctl.fano.STN"])) / 2
    assert np.isfinite(f["ctl.coh/sig.STN-TI"]) and -1 <= f["les.cos.TI-TA"] <= 1
    assert len(list(tmp_path.glob("*.json"))) == 2
    monkeypatch.setattr(lp, "simulate", lambda task: pytest.fail("the cache was ignored"))
    assert _features(lp.conditions(cfg, 0)) == pytest.approx(f, nan_ok=True)


def test_a_silent_population_is_not_scored(monkeypatch):
    """It has no synchrony, so it meets neither reading and is counted apart."""
    def fake(task):
        fano = {"down": 1.0, "silent": float("nan"), "same": 2.0}.get(task["network"].get("state"), 2.0)
        r = {f"{m}.{p}": 2.0 for m in ("fano", "oi") for p in ("TA", "STN")}
        return {**r, "fano.TA": fano, "rate.TI": 1.0, "rate.TA": 1.0, "cv.TI": 1.0, "cv.TA": 1.0}
    monkeypatch.setattr(lp, "simulate", fake)
    conds = [{"name": n, "network": {"state": n}} for n in ("lesion", "down", "silent", "same")]
    signs = {"signs_from": "lesion", "signs": {"down": {"TA": "+/0"}, "silent": {"TA": "+/0"}, "same": {"TA": "-/0"}}}
    f = _features(lp.conditions({**BASE, "conditions": conds, **signs}, 0))
    assert [f[f"signs.fano.{k}"] for k in ("printed", "scored", "unscorable")] == [3, 2, 1]
    assert f["signs.fano.plus_is_less"] == 0.5 and f["signs.fano.plus_is_more"] == 0      # no change meets neither
    f = _features(lp.conditions({**BASE, "conditions": conds, **signs, "signs": {"silent": {"TA": "-/0"}}}, 1))
    assert np.isnan(f["signs.fano.plus_is_less"]) and f["signs.fano.unscorable"] == 1     # and no gate can pass on it


def test_inhibition_arithmetic(monkeypatch):
    def fake(task):
        """No inhibition 10 x drive; FSN takes 4, TA 3, MSNs 2 x drive^4."""
        cut, v = task["network"]["g_scale"], task["network"]["ext_factor"]["D1"]
        r = 10 * v - (0 if "FSN-D1" in cut else 4) - (0 if "TA-D1" in cut else 3) - (0 if "D1-D1" in cut else 2 * v**4)
        return {"rate.D1": r, "rate.D2": r, "rate.TI": 1.0, "rate.TA": 1.0, "cv.TI": 1.0, "cv.TA": 1.0}
    monkeypatch.setattr(lp, "simulate", fake)
    out = lp.inhibition({**BASE, "levels": [0.8, 1.5]}, 0)
    f = _features(out)
    assert f["D1.low.MSN-FSN"] == pytest.approx(2 * 0.8**4 - 4) and f["D2.high.MSN-TA"] == pytest.approx(2 * 1.5**4 - 3)
    assert f["D1.share_rise"] > 0 and out["D1_none"]["y"] == pytest.approx([8, 15])


def test_selection_outcomes(monkeypatch):
    def fake(task):
        if task.get("kind") != "selection":
            return {"rate.SNr": 20.0}
        return {"snr_hz": [[5.0 if a > 1 else 20.0, 5.0 if b > 2 else 20.0] for _ in range(task["trials"])
                           for a, b in task["pairs_of_inputs"]], "rest.rate.SNr": 20.0}
    monkeypatch.setattr(lp, "simulate", fake)
    cfg = {**BASE, "networks": 2, "levels": [1, 2, 3], "share": 0.2, "trials": 2, "reference": {}, "reference_s": 1.0,
           "conditions": [{"name": "x"}], "compare": [["x", "x"]]}
    f = _features(lp.selection(cfg, 0))
    assert f["x.strong_only"] == 1 and f["x.dual_top"] == 1 and f["x.dual"] == pytest.approx(1 / 6)
    assert f["x.none"] == pytest.approx(1 / 6) and f["x-x.dual"] == 0


def test_selection_runs():
    cfg = {**BASE, "levels": [1, 3], "share": 0.2, "trials": 1, "reference": {"channels": "D1+D2"}, "reference_s": 1.0,
           "conditions": [{"name": "both", "network": {"channels": "D1+D2"}}]}
    f = _features(lp.selection(cfg, 0))
    assert f["both.strong_only"] + f["both.weak_only"] <= 1 and f["both.rest.rate.SNr"] > 0
