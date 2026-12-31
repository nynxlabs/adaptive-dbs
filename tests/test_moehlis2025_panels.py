"""The panels run and add up, on short runs with far-off seeds and made-up settings. No result is checked or printed."""
import numpy as np

from adapters import moehlis2025_panels as m

QUICK = {"beta": 1.0, "t_end_ms": 30.0, "sync_window_ms": (14.0, 20.0), "dt_ms": 0.02}


def test_pairs_wiring(monkeypatch):
    monkeypatch.setattr(m, "CASES", {k: (0.3, 0.02) for k in m.CASES})
    monkeypatch.setattr(m, "BETAS", np.array([0.2, 0.4]))
    monkeypatch.setattr(m, "SYNC", (-0.3, 0.1))
    s = m.pairs({"steps": 400}, 0)
    feats = dict(zip(s["features"]["x"], s["features"]["y"]))
    assert np.isfinite(list(feats.values())).all()
    assert {f"{c}_{k}" for c in m.CASES for k in ("l2_u1", "near_u2", "sweep_u2_worst")} <= set(feats)
    # a weak stimulus moves the phase difference little, towards the sign of beta
    assert all(feats[f"{c}_phi_u_star"] > 0.02 for c in m.CASES) and feats["sync_phi_u_star"] < 0.1


def test_realization_lanes():
    t = np.linspace(0, 5.0, 101)
    u = {k: a * np.sin(t) for a, k in enumerate(m.INPUTS, 1)}
    out = m.realization(QUICK, 900_100, t, u)
    assert set(out) == set(m.LANES) and out["off"][0] == 0 and out["off"][2] == 0
    for lane in m.INPUTS:
        energy, _, started = out[lane]
        assert (energy > 0) == (started > 0)
    assert out == m.realization(QUICK, 900_100, t, u)


def test_population_table(monkeypatch):
    monkeypatch.setenv("SCRUFF_WIDTH", "2")
    s = m.population({**QUICK, "realizations": 2}, 901)
    feats = dict(zip(s["features"]["x"], s["features"]["y"]))
    assert {f"{k}_{lane}" for lane in m.INPUTS for k in ("energy", "energy_ratio", "sync")} - {"energy_ratio_u_star"} <= set(feats)
    assert feats["energy_u1"] == np.mean(s["energy_each_u1"]["y"]) and s["energy_each_u1"]["x"] == [901000.0, 901001.0]
