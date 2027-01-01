"""Wiring of the Pavlides 2015 panels and fit, on made-up parameters: no printed set is simulated here,
so nothing below says how the models compare with the paper."""
import json

import numpy as np
import pytest

import adapters.pavlides2015_fit as fit
import adapters.pavlides2015_panels as panels
from plants.parkinsons.pavlides2015 import Params
from plants.parkinsons.pavlides2015.params import FITTED

TOY = Params(w_SG=1.0, w_GS=1.0, w_CS=1.0, w_SC=3.0, w_GG=0.5, w_CC=3.0, C=60.0, Str=5.0, T_CC=4.25,
             tau_E=15.0, tau_I=15.0, B_E=10.0, B_I=10.0, M_E=60.0, M_I=250.0)
CONFIG = {"assignment": "by_w_SC", "dt_ms": 0.1, "history": 0.0, "t_ms": 600, "window_ms": 200}


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(panels, "MODELS", {"resonance": lambda a: TOY.with_(w_SC=0.0), "feedback": lambda a: TOY})
    monkeypatch.setattr(panels, "feedback", lambda a: TOY)


def _features(out):
    json.dumps(out)
    return dict(zip(out["features"]["x"], out["features"]["y"]))


def test_cycle_stats_on_a_known_wave():
    t = np.arange(1000)
    s = panels.cycle_stats(60 + 25 * np.sin(2 * np.pi * 13.7 * t / 1000 + 0.3))
    assert s["freq"] == pytest.approx(13.7, abs=0.02) and s["amp"] == pytest.approx(50, abs=0.2)
    assert s["mean"] == pytest.approx(60, abs=0.2)
    flat = panels.cycle_stats(60 + 0.1 * np.sin(t))
    assert flat["freq"] == 0.0 and flat["mean"] == pytest.approx(60, abs=0.01)


def test_fig3_entry(toy):
    f = _features(panels.fig3(CONFIG | {"model": "resonance"}, 0))
    assert f["w_SC_block_change"] == 0.0  # nothing to block in a resonance model
    f = _features(panels.fig3(CONFIG | {"model": "feedback"}, 0))
    assert f["w_SC_block_change"] > 0.0 and np.isfinite(f["S_mean"])


def test_blocking_the_cortex_uses_its_mean_rate(toy):
    _, runs = panels.with_blocks(TOY, CONFIG)
    assert set(runs) == {"intact", "w_SG", "w_GS", "w_CS", "Str", "w_SC"}
    assert not np.array_equal(runs["w_CS"], runs["intact"])


def test_linear_entries(toy):
    f = _features(panels.fig5(CONFIG, 0))
    assert {"threshold_long", "freq_cortex", "unstable_together"} <= set(f)
    out = panels.fig6a(CONFIG, 0)
    assert len(out["frequency"]["x"]) == 63 and "rises" in _features(out)


def test_cost_is_eq_6():
    terms = fit.cost_terms(TOY, last_term="one_sided")
    assert set(terms) == {"rates", "frequency", "cuts", "striatum"} and min(terms.values()) >= 0
    assert fit.cost_terms(TOY, last_term="squared")["striatum"] >= terms["striatum"]
    # nothing oscillates: the frequency line is k * 14^2, the striatal line both full data amplitudes
    still = fit.cost_terms(TOY.with_(w_SG=0, w_GS=0, w_CS=0, w_SC=0, w_CC=0), last_term="one_sided")
    assert still["frequency"] == pytest.approx(20 * 14 ** 2)
    assert still["cuts"] == pytest.approx(0, abs=1e-6)
    assert still["striatum"] == pytest.approx(120 ** 2 + 110 ** 2, rel=1e-4)
    with pytest.raises(ValueError):
        fit.cost_terms(TOY, last_term="other")


def test_ranges():
    assert fit.ranges("resonance", 30.0)["w_SC"] == (0.0, 0.0)
    assert fit.ranges("feedback", 30.0)["C"] == (0.0, 30.0)
    assert set(fit.ranges("feedback", 30.0)) == set(FITTED)
    x = fit._reflect(np.array([-0.2, 1.3, 0.4, 5.0]), np.zeros(4), np.array([1.0, 1.0, 1.0, 0.0]))
    np.testing.assert_allclose(x, [0.2, 0.7, 0.4, 0.0])


def test_a_chain_repeats_stays_in_range_and_resumes(tmp_path):
    kw = {"evals": 4, "input_max": 300.0, "last_term": "one_sided"}
    a = fit.anneal("resonance", 7, **kw)
    assert a == fit.anneal("resonance", 7, **kw) and a["params"]["w_SC"] == 0.0
    r = fit.ranges("resonance", 300.0)
    assert all(r[k][0] <= v <= r[k][1] for k, v in a["params"].items())
    path = tmp_path / "c.json"
    assert fit._chain((path, "resonance", 7, kw)) == a
    path.write_text(json.dumps(a | {"cost": -1.0}))
    assert fit._chain((path, "resonance", 7, kw))["cost"] == -1.0  # a finished chain is read, not rerun
