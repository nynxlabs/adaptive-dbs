"""Wiring of the Wilson & Moehlis 2015 panels at currents the paper doesn't use, with tiny grids and short runs: not a result."""
import json

import numpy as np
import pytest

from adapters import wilson2015_panels as panels
from plants.parkinsons.wilson2015 import HODGKIN_HUXLEY, THALAMIC

CONFIG = {"tau_r_scale": 1.0, "method": "next", "M": 80, "total_ms": 150, "start": "uniform", "syn_sign": 1}


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(panels, "THALAMIC", THALAMIC.at(3.0))
    monkeypatch.setattr(panels, "HODGKIN_HUXLEY", HODGKIN_HUXLEY.at(14.0))
    monkeypatch.setattr(panels, "GRID", {"tc_S": (10,), "hh_S": (1,), "hz": (60,), "le_hz": (60,)})
    monkeypatch.setattr(panels, "N", 10)
    monkeypatch.setattr(panels, "SNAPSHOTS", 2)
    monkeypatch.setattr(panels, "DISCARD_MS", 5.0)


def features(out):
    json.dumps(out)
    f = dict(zip(out["features"]["x"], out["features"]["y"], strict=True))
    assert np.isfinite(list(f.values())).all()
    return f


def test_theory_entries():
    assert set(features(panels.cells(CONFIG, 0))) == {"hh_hz", "tc_hz", "tc_period_ms"}
    f = features(panels.clusters_panel(CONFIG, 0))
    assert sum(not k.endswith(("stable", "monotonic")) for k in f) == len(panels.TC_POINTS) + len(panels.HH_POINTS)
    f = features(panels.lyapunov_panel(CONFIG, 0))
    assert {f"tc_{S}_{hz}" for S, hz in panels.LE_POINTS} | {"hh_max"} <= set(f)


@pytest.mark.parametrize("name, gaps", [("fig2", {"tc_83", "tc_94", "tc_120"}), ("fig7", {"sine_94", "sine_83"}),
                                        ("fig8", {"syn_180"}), ("fig11", {"hh_127", "hh_175", "hh_260"})])
def test_population_entries(name, gaps):
    f = features(getattr(panels, name)(CONFIG, 0))
    assert {k[:-4] for k in f if k.endswith("_gap")} == gaps
    for run in {k[:-6] for k in f if k.endswith("_peaks")}:
        assert sum(v for k, v in f.items() if k.startswith(run + "_share")) == pytest.approx(1)


def test_one_group_at_three_phases_is_pooled_as_three_peaks():
    """Why Fig. 8 needs care: 50 snapshots of a single group that moves on a third of a cycle each time."""
    noise = np.random.default_rng(0).normal(0, 0.02, (50, 100))
    shares = panels.trough_shares(np.arange(50)[:, None] / 3 + 0.1 + noise)
    assert np.allclose(np.sort(shares), [0.32, 0.34, 0.34])
