"""Wiring of the Zimet 2025 panels on made-up curves, limits and short runs: not a result."""
import json
import math

import numpy as np
import pytest

import adapters.zimet2025_panels as panels
from plants.parkinsons.zimet2025 import sinusoidal, sniper

PAIRS = {"steps": 400, "cycles": "saturation"}
POPULATION = {"steps": 400, "beta": 1.0, "dt_ms": 0.01, "noise": "white", "trigger": "above"}


@pytest.fixture
def small(monkeypatch):
    toys = {"sin": sinusoidal(0.3), "sniper": sniper(0.3), "hh": sinusoidal(0.2), "rhh": sniper(0.4)}
    monkeypatch.setattr(panels, "response", toys.__getitem__)
    monkeypatch.setattr(panels, "CASES", {k: {"beta": 1.5, "phi0": 0.05, "u_max": (0.15, 0.05), "large": (4.0, 9.0)}
                                          for k in toys})
    monkeypatch.setattr(panels, "REALIZATIONS", 2)
    monkeypatch.setattr(panels, "ENERGY_U_MAX", (0.05, 0.1, 0.5, 1.5))
    monkeypatch.setattr(panels, "DURATION_MS", 20.0)


@pytest.mark.parametrize("name, config", [("pairs", PAIRS), ("pairs", PAIRS | {"cycles": 2}), ("fig6", PAIRS)])
def test_entry_runs(small, name, config):
    out = getattr(panels, name)(config, 0)
    json.dumps(out)
    assert len(out["features"]["x"]) == len(set(out["features"]["x"])) == len(out["features"]["y"])
    assert np.isfinite(out["features"]["y"]).all()


def test_simulation_adds_up_and_none_means_none():
    u = np.full(40, 0.8)  # 2 ms
    config = POPULATION | {"trigger": "above"}
    run = panels.simulate(u, config, 10_001, order=True, duration_ms=20.0)
    assert run["cycles"] >= 1 and len(run["mean_v"]) == 400 and len(run["r"]) == 2
    assert run["energy"] == pytest.approx(run["cycles"] * 0.64 * 2.0, abs=0.64 * 2.0)
    assert np.all((run["r"] >= 0) & (run["r"] <= 1))
    off = panels.simulate(None, config, 10_001, order=False, duration_ms=20.0)
    assert off["energy"] == 0.0 and off["cycles"] == 0


def test_chop_difference():
    prc = sniper(0.3)
    free = panels.optimal_stimulus(prc, 1.5, math.inf, steps=400)
    assert panels.chop_difference(free, free) == 0.0
    tight = panels.optimal_stimulus(prc, 1.5, 0.05, steps=400)
    assert 0.0 <= panels.chop_difference(tight, free) < 0.5


def test_population_entry_runs(small):
    out = panels.population(POPULATION, 300)
    json.dumps(out)
    f = dict(zip(out["features"]["x"], out["features"]["y"], strict=True))
    assert np.isfinite(list(f.values())).all()
    assert f["none_energy"] == 0.0 and f["none_cycles"] == 0.0
    assert {f"{k}_r" for k in ("none", "0.5", "1.5", "free")} <= set(f)
    assert len(out["r_free"]["x"]) == 2 and out["energy"]["x"] == [0.05, 0.1, 0.5, 1.5]
