"""Wiring of the Dovzhenok 2013 panels on made-up parameters, over a fraction of a second. Nothing below
says anything about the paper's results."""
import json

import numpy as np
import pytest

import adapters.dovzhenok2013_panels as panels

BASE = {"T_ms": 100, "tau_s_ms": 50, "C1": 0.04, "w1": 0.3, "w2": [0.0, 0.1]}
TOY = BASE | {"params": "plants.parkinsons.dovzhenok2013.toy:toy_params", "wiring_only": True, "I_app": 5, "dt_ms": 0.1,
              "sample_ms": 1.0, "v0_mV": [-70, -50], "on_ms": 110, "settle_ms": 10, "record_ms": 100, "pc_fraction": 0.8,
              "pc_scaled": False, "g_syn": [0.9, 1.3], "K_f": [35, 45], "strongest": 1}


def _features(out):
    json.dumps(out)
    return dict(zip(out["features"]["x"], out["features"]["y"]))


def test_without_parameters_a_simulation_stops():
    for bad in ({"params": None}, {"wiring_only": False}):
        for entry in (panels.fig4, panels.gsyn, panels.electrodes):
            with pytest.raises(panels.MissingParameters):
                entry(TOY | bad, 0)


def test_components():
    t = np.arange(5000) / 1000.0
    a, b = np.sin(2 * np.pi * 10 * t), np.cos(2 * np.pi * 10 * t)
    assert panels.n_components(np.stack([a] * 10, 1), 0.8, scaled=False) == 1
    assert panels.n_components(np.stack([a] * 5 + [b] * 5, 1), 0.8, scaled=False) == 2
    x = np.random.default_rng(0).normal(size=(5000, 10))
    assert panels.n_components(x, 0.8, scaled=False) == 8  # ten equal parts: eight make 80%, with sampling noise
    big = np.stack([100 * a] + [x[:, i] for i in range(9)], 1)
    assert panels.n_components(big, 0.8, scaled=False) == 1 < panels.n_components(big, 0.8, scaled=True)
    assert np.isnan(panels.n_components(np.ones((10, 3)), 0.8, scaled=False))


def test_burst_period():
    t = np.arange(5000.0)
    r = np.stack([0.5 + 0.2 * np.sin(2 * np.pi * t / 97 + k) for k in range(10)], 1)
    assert panels.burst_period(r, 1.0) == pytest.approx(97, abs=0.3)


def test_setups_entry():
    f = _features(panels.setups(BASE, 0))
    assert len(f) == 11 and f["tau_ms"] == 50


def test_fig4_entry():
    out = panels.fig4(TOY, 0)
    f = _features(out)
    assert 0 < f["stim_peak_strong"] <= 1.6 * 45 and np.isfinite(f["change_strong"])
    assert len(out["v5_strong"]["x"]) == 220


def test_stimulation_waits_for_its_switch_and_zero_gain_is_no_stimulation():
    lanes = [panels.Condition(0.9, 0.0), panels.Condition(0.9, 35.0), panels.Condition(0.9, 0.0, sites=(5,), w2=0.1)]
    v = panels.simulate(TOY, lanes, 3, on_ms=120, record_ms=(0, 200))["v"]
    np.testing.assert_array_equal(v[:, 0], v[:, 2])
    np.testing.assert_array_equal(v[:121, 0], v[:121, 1])
    assert not np.allclose(v[121:, 0], v[121:, 1])


def test_sweep_entries():
    out = panels.gsyn(TOY, 0)
    assert {"max_change_0.9", "min_change_1.3", "pc_off_0.9"} <= set(_features(out)) and len(out["strongest"]["x"]) == 2
    out = panels.electrodes(TOY, 0)
    f = _features(out)
    assert len(out["strong"]["x"]) == 10 and f["strong_less_synchronous"] + f["strong_more_synchronous"] <= 10
