"""Wiring of the Tse 2026 panels on tiny grids, short runs and made-up constants: not a result."""
import json

import numpy as np
import pytest

import adapters.tse2026_panels as panels
from plants.parkinsons.tse2026 import Cell, Population, RateParams
from plants.parkinsons.tse2026.params import POPS, Sweep

RATE = {"dt_ms": 0.5, "window_ms": 200.0, "start": "targets", "amplitude": "peak_to_peak", "on_ms": 975.0, "end_ms": 1500.0, "floor": 1.0,
        "grid": {"drive": [-60, -20], "g": [0.0, 4.0], "hopf_drive": [-100, 0, 100], "hopf_g": [1.0, 2.0],
                 "delay": [0.0, 4.0, 8.0, 12.0, 16.0], "delay_g": [1.0, 4.0]}}
CELLS = {"points": 21, "steps": 40, "lif_reset": -0.2, "shape": "square", "cells": 4}
TOY = {"LIF": Cell("LIF", 1.45, 0.5, 1.8, 0.0), "QIF": Cell("QIF", 0.9, 0.2, 1.7, -0.1),
       "EIF": Cell("EIF", 0.3, 0.1, 1.9, 0.0, slope=0.2, v_t=0.1)}


@pytest.fixture
def small(monkeypatch):
    toy = {p: Population(40.0, 0.05, 1.0, -5.0, 12.0) for p in POPS}
    monkeypatch.setattr(panels, "RateParams", lambda **k: RateParams(populations=toy, **k))
    monkeypatch.setattr(panels, "EXAMPLES", TOY)
    monkeypatch.setattr(panels, "TABLE3", {k: Sweep(c, (c.current, 1.1 * c.current), (0.5 * c.a, c.a)) for k, c in TOY.items()})
    monkeypatch.delenv("ADAPTIVE_DBS_WORKERS", raising=False)


@pytest.mark.parametrize("name,config", [("fig3", RATE), ("fig4", RATE), ("fig3", RATE | {"start": "zero", "amplitude": "half"}),
                                         ("examples", CELLS), ("sweeps", CELLS), ("sweeps", CELLS | {"shape": "sine"})])
def test_entry_runs(small, name, config):
    out = getattr(panels, name)(config, 0)
    json.dumps(out)
    for series in out.values():
        assert len(series["x"]) == len(series["y"]) == len(set(series["x"]))


def test_fig3_window_shows_the_switch(small):
    out = panels.fig3(RATE, 0)
    x, base, on = out["d0_proto"]["x"], np.array(out["none_proto"]["y"]), np.array(out["d0_proto"]["y"])
    assert x[0] == 900.0 and x[-1] == 1500.0
    np.testing.assert_allclose(base[:75], on[:75])
    assert abs(base[100] - on[100]) > 1e-6


def test_one_window():
    assert panels.one_window([0, 1, 1, 0])
    assert not panels.one_window([1, 1, 0]) and not panels.one_window([0, 1, 0, 1, 0]) and not panels.one_window([0, 0])


def test_largest_rise():
    assert panels.largest_rise(np.array([[3.0, 2.0, 1.0], [5.0, 4.0, 4.5]])) == 0.5
    assert panels.largest_rise(np.array([[3.0, 2.0]])) == -1.0


def test_in_phase_borders():
    assert panels._in_phase([-60.0, 0.0, 89.0, 91.0, 200.0]).tolist() == [True, True, True, False, False]
