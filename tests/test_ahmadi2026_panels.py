"""The panel entries run end to end on tiny networks and short windows. Nothing here is a result."""
import numpy as np
import pytest

from adapters import ahmadi2026_panels as panels
from plants.parkinsons.ahmadi2026 import Wiring
from plants.parkinsons.ahmadi2026 import analysis as a
from plants.parkinsons.ahmadi2026 import params as p

CONFIG = {"spike_at": "peak", "noise_step_ms": 0.1, "start": "leak", "smooth_ms": 2.0, "apart": 0.5, "cycle": "local",
          "networks": 2, "starts": 2}


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(panels, "Wiring", lambda seed: Wiring(seed, n_e=40, n_i=10))
    monkeypatch.setattr(p, "TRANSIENT_MS", 20)
    monkeypatch.setattr(panels, "WINDOW_MS", 400)
    monkeypatch.setattr(panels, "SINGLE_PA", (50.0, 225.0))
    monkeypatch.setattr(panels, "REPEATED_PA", (60.0, 250.0))
    monkeypatch.setattr(panels, "N_PULSES", 3)


@pytest.mark.parametrize("entry", ["baseline", "single", "repeated"])
def test_entry_runs_and_repeats(entry, monkeypatch):
    config = CONFIG | ({"starts": 1} if entry == "single" else {})
    first = getattr(panels, entry)(config, 0)
    assert all(len(s["x"]) == len(s["y"]) and s["kind"] in ("curve", "table") for s in first.values())
    assert np.isfinite(first["features"]["y"]).all()
    monkeypatch.setenv("SCRUFF_WIDTH", "2")
    np.testing.assert_array_equal(first["features"]["y"], getattr(panels, entry)(config, 0)["features"]["y"])
    with pytest.raises(ValueError):
        panels._readings(CONFIG | {"cycle": "live"})


def test_no_pulse_gives_no_response():
    net = panels._settled(CONFIG, 0)[0]
    peaks = panels._readings(CONFIG)[1]
    for s in panels._starts(net, CONFIG):
        activity = panels._pulsed(net, [s["last"] + 0.5 * s["cycle"]], 0.0)
        t, _ = peaks.next(activity, s["cycle"], s["last"], s["last"] + 0.5 * s["cycle"])
        assert a.nprc(s["last"], t, s["cycle"]) == 0.0 and a.pff(activity) == s["pff"]


def test_zero_pulses_show_no_effect(monkeypatch):
    monkeypatch.setattr(panels, "SINGLE_PA", (0.0, 225.0))
    real = panels._pulsed
    monkeypatch.setattr(panels, "_pulsed", lambda net, onsets, amplitude: real(net, onsets, 0.0))
    monkeypatch.setattr(panels, "PHASES", (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9))
    for entry, zero, nan in (("single", ("dpff_05", "nprc_early", "nprc_late", "narc_start", "narc_end", "narc_min_weakest", "narc_min_share"),
                              ("dpff_05_z", "dpff_09_z", "nprc_growth")),
                             ("repeated", ("after_10_60", "positive_share_change"), ("after_10_z_60", "extra_z_250", "trend_weakest"))):
        out = getattr(panels, entry)(CONFIG | {"starts": 1}, 0)["features"]
        f = dict(zip(out["x"], out["y"]))
        np.testing.assert_allclose([f[k] for k in zero], 0.0, atol=1e-12)
        assert np.isnan([f[k] for k in nan]).all()


def test_per_network_and_z():
    x = np.arange(4.0)
    np.testing.assert_array_equal(panels._per_network(x, CONFIG), [0.5, 2.5])
    assert panels._z(np.array([1.0, 3.0])) == 2.0


def test_a_pulse_changes_nothing_before_it():
    net = panels._settled(CONFIG, 0)[0]
    quiet, pulsed = panels._pulsed(net, [], 0.0), panels._pulsed(net, [200.0], 250.0)
    np.testing.assert_array_equal(quiet[:200], pulsed[:200])
    assert not np.array_equal(quiet, pulsed)
