"""The panel entries run end to end on tiny networks and short runs. Nothing here is a result."""
import numpy as np
import pytest

from adapters import sheheitli2026_panels as panels
from plants.parkinsons.sheheitli2026 import Wiring

CONFIG = {"decay": "euler", "floor_kernel": "sigma", "filter_order": 4, "cell_current": 13.0, "replications": 2, "run_s": 4,
          "keep_s": 3, "cold_s": 1}


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(panels, "Wiring", lambda seed, loop=False: Wiring(seed, loop=loop, n_stn=60, n_gpe=30))
    monkeypatch.setattr(panels, "MAP_J", (0.025, 0.35))
    monkeypatch.setattr(panels, "SWEEP_J", (0.1, 0.2, 0.26))
    monkeypatch.setattr(panels, "DELAYS_MS", (3.0, 6.0, 10.0))


@pytest.mark.parametrize("entry", ["cells", "regimes", "transitions", "coarse_map", "hysteresis", "loop"])
def test_entry_runs_and_repeats(entry, monkeypatch):
    first = getattr(panels, entry)(CONFIG, 0)
    assert all(len(s["x"]) == len(s["y"]) and s["kind"] in ("curve", "table") for s in first.values())
    if entry == "regimes":
        monkeypatch.setenv("SCRUFF_WIDTH", "2")
        again = panels.regimes(CONFIG, 0)
        np.testing.assert_array_equal(first["features"]["y"], again["features"]["y"])


def test_repeats_without_an_index_are_left_out():
    assert panels._measured([0.02, np.nan, 0.04], 0.0) == pytest.approx(0.03)
    assert panels._measured([np.nan, 0.005, 0.005, np.nan], 1.0, np.median) == 0.005
    assert panels._measured([np.nan, np.nan], 0.0) == 0.0


def test_rank_correlation():
    x = np.arange(5.0)
    assert panels._rank_corr(x, np.array([5.0, 4.0, 3.0, 3.0, 1.0])) < -0.9
    assert np.isnan(panels._rank_corr(x, np.array([5.0, 4.0, 3.0, np.nan, np.nan])))


def test_jump_is_the_largest_change(monkeypatch):
    monkeypatch.setattr(panels, "SWEEP_J", (0.1, 0.2, 0.3, 0.4))
    assert panels._jump(np.array([0.1, 0.2, 1.5, 1.6])) == (0.2, 0.3)
