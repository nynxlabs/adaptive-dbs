"""Wiring of the Dovzhenok 2012 panels on tiny grids, short runs and made-up strengths: not a result."""
import json

import numpy as np
import pytest

import adapters.dovzhenok2012_panels as panels
from plants.parkinsons.dovzhenok2012 import Strengths

CONFIG = {"v_sf": -85.0, "dt_ms": 0.02, "window_s": 0.82, "average": "ratios", "normal_g_sf": "listed"}
TOY = Strengths(g_FG=0.05, g_GS=0.3, g_SF=0.2, g_FS=0.1, g_SG=0.05, g_AHP=3.0)


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(panels, "SKIP_MS", 0.0)
    monkeypatch.setattr(panels, "RUN_MS", 820.0)
    monkeypatch.setattr(panels, "PARKINSONIAN", TOY)
    monkeypatch.setattr(panels, "NORMAL", TOY)
    monkeypatch.setattr(panels, "dopamine", lambda a, b: TOY)
    monkeypatch.setattr(panels, "GRID", {"s1_line": (1.0, 1.5, 2.0), "s": (1.0, 1.9), "conductance": (0.1, 1.0),
                                         "eps_slow": (0.1, 1.0), "eps_fast": (1.0, 20.0), "delay_ms": (0.0, 5.0, 10.0)})


@pytest.mark.parametrize("name", ["fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "fig8"])
def test_entry_runs(small, name):
    out = getattr(panels, name)(CONFIG, 0)
    json.dumps(out)
    assert len(out["features"]["x"]) == len(set(out["features"]["x"])) == len(out["features"]["y"])


def test_refuses_a_setting_it_does_not_have(small):
    with pytest.raises(ValueError):
        panels.fig2(CONFIG | {"typo": 1}, 0)


def test_explained_by_finds_stripes():
    a, b = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    z = np.cos((b - a) * 0.9)
    assert panels.explained_by(z, b - a) == pytest.approx(1.0)
    assert panels.explained_by(z, b + a) < 0.2
    noise = np.random.default_rng(0).normal(size=(20, 20))
    assert abs(panels.explained_by(noise, b - a)) < 0.2


def test_rank_correlation():
    x = np.array([1.0, 2, 2, 5, 9])
    assert panels.rank_correlation(x, np.exp(x)) == pytest.approx(1.0)
    assert panels.rank_correlation(x, -x) == pytest.approx(-1.0)
    assert np.isnan(panels.rank_correlation(x, np.ones(5)))
