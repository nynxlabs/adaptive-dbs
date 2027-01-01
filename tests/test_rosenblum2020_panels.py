"""Wiring of the Rosenblum 2020 panels on tiny ensembles and short runs: not a result."""
import json

import numpy as np
import pytest

import adapters.rosenblum2020_panels as panels

SETTINGS = {"gap": "end", "halvings": 0}


@pytest.fixture
def small(monkeypatch):
    monkeypatch.delenv("RL_DBS_WORKERS", raising=False)  # worker processes would not see the small sizes
    monkeypatch.setattr(panels, "START_S", 120.0)
    monkeypatch.setattr(panels, "END_S", 360.0)
    monkeypatch.setattr(panels, "WINDOW_S", 160.0)
    monkeypatch.setattr(panels, "BASELINE_S", 60.0)
    monkeypatch.setattr(panels, "REALIZATIONS", dict.fromkeys(panels.REALIZATIONS, 1))
    plant = panels._plant
    monkeypatch.setattr(panels, "_plant", lambda job, seed: plant(job | {"n": 12}, seed))


@pytest.mark.parametrize("name, config, extra", [
    ("bvp", SETTINGS, "free_period"),
    ("bvp", SETTINGS | {"gap": "onset", "halvings": 1}, "free_period"),
    ("charge", SETTINGS | {"psi_sign": -1, "balance": "longer"}, "case9_S"),
    ("charge", SETTINGS | {"psi_sign": 1, "balance": "stronger"}, "case9_S"),
    ("rossler", SETTINGS, "detune_worst"),
])
def test_entry_runs(small, name, config, extra):
    out = getattr(panels, name)(config, 900)
    json.dumps(out)
    f = dict(zip(out["features"]["x"], out["features"]["y"], strict=True))
    assert len(f) == len(out["features"]["x"]) and extra in f
    assert np.isfinite(list(f.values())).all()


def test_pulse_shapes_refuse_merging_pulses():
    with pytest.raises(ValueError, match="merge"):
        panels.charge(SETTINGS | {"gap": "onset", "psi_sign": -1, "balance": "longer"}, 900)


def test_a_diverging_case_scores_zero(small, monkeypatch):
    class Failing(panels.RosenblumPlant):
        def step(self, duration_s, command):
            if command.on:
                raise FloatingPointError
            return super().step(duration_s, command)

    make = panels._plant

    def plant(job, seed):
        p = make(job, seed)
        p.__class__ = Failing
        return p
    monkeypatch.setattr(panels, "_plant", plant)
    out = panels.simulate(panels._rossler_job() | {"gap": "end", "halvings": 0, "seed": 90_020, "keep": True})
    assert out["S"] == 0.0 and out["diverged"] == 1.0 and len(out["curves"]["x"][0])


def test_bunches():
    fired = [(1.0, 1, 0.1), (5.0, 1, 0.1), (6.0, 1, 0.1), (7.0, 1, 0.1), (20.0, -1, 0.1), (21.0, -1, 0.1), (40.0, 1, 0.1)]
    assert panels.bunches(fired, 2.0, 4.0) == [3, 2]
    assert panels.bunches([], 2.0, 4.0) == []


def test_frequency():
    t = np.arange(0, 200, 0.05)
    assert panels._frequency(3 + np.cos(0.7 * t), 0.05) == pytest.approx(0.7, rel=5e-3)
