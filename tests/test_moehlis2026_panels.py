"""Wiring of the Moehlis 2026 panels on a made-up curve, limits and short runs: not a result."""
import json

import numpy as np
import pytest

import adapters.moehlis2026_panels as panels
from adapters.phase_response import PhaseResponse

TOY = PhaseResponse(9.0, 0.05, np.array([-0.12, 0.05]), np.array([0.2, 0.03]))
RUN = {"beta": 1.5, "u_max": 0.15, "steps": 400, "trigger": "above", "threshold_mv": -30.0, "hold_ms": 0.05, "duration_ms": 20.0,
       "order_every_ms": 10.0, "order_from_ms": 10.0, "redraw_currents": False, "common": {"n": 6, "noise_d": 0.3}}
CASE = {"population": {}, "stimulated": True, "order": True, "realizations": 2}


@pytest.fixture(autouse=True)
def toy(monkeypatch):
    monkeypatch.setattr(panels, "response", lambda: TOY)


def features(out):
    json.dumps(out)
    f = dict(zip(out["features"]["x"], out["features"]["y"], strict=True))
    assert np.isfinite(list(f.values())).all()
    return f


def test_pairs_entry():
    f = features(panels.pairs({"beta": 1.5, "u_max": [None, 0.1], "phi0": 0.01, "cycles": 2, "steps": 400}, 0))
    for key in ("free", "0.1"):
        assert f[f"{key}_charge"] < 1e-7 and f[f"{key}_ratio"] > 1.0
        # a tiny difference over few cycles grows as the linear theory says
        assert f[f"{key}_fit_over_calc"] == pytest.approx(1.0, abs=0.35)
    assert f["0.1_peak"] == pytest.approx(0.1) and f["free_peak"] > 0.1


@pytest.mark.parametrize("trigger", ["above", "crossing"])
def test_one_realization_adds_up_and_none_means_none(trigger):
    u = np.full(40, 0.8)  # 2 ms
    run = panels.simulate(u, RUN["common"], RUN | {"trigger": trigger}, 900_001, order=True)
    assert run["cycles"] >= 1 and len(run["mean_v"]) == 400 and len(run["r"]) == 2
    assert run["energy"] == pytest.approx(run["cycles"] * 0.64 * 2.0, abs=0.64 * 2.0)
    off = panels.simulate(None, RUN["common"], RUN, 900_001, order=False)
    assert off["energy"] == 0.0 and off["cycles"] == 0


def test_population_entry(monkeypatch):
    cases = {"none": CASE | {"stimulated": False}, "hom": CASE, "synaptic": CASE | {"population": {"coupling": "synaptic"}},
             "currents": CASE | {"population": {"i_b_sd": 0.2}, "order": False}}
    out = panels.population(RUN | {"cases": cases}, 900)
    f = features(out)
    assert f["none_energy"] == 0.0 and f["none_cycles"] == 0.0 and f["hom_cycles"] > 0
    assert f["cycle_charge"] < 1e-4  # trapezoid error of a 400-step cycle
    assert {"none_r", "hom_r", "synaptic_r"} <= set(f) and "currents_r" not in f
    monkeypatch.setenv("SCRUFF_WIDTH", "1")
    seen = []
    monkeypatch.setattr(panels, "_job", lambda a: seen.append(a[1].get("draw_seed", 0)) or {"energy": 1.0, "cycles": 1, "mean_v": np.zeros(400)})
    network = CASE | {"population": {"alpha_sd_share": 0.2}, "order": False}
    panels.population(RUN | {"cases": {"currents": cases["currents"], "network": network}, "redraw_currents": True}, 900)
    assert len(set(seen[:2])) == 2 and seen[2:] == [0, 0]  # new currents every run, one network for all
