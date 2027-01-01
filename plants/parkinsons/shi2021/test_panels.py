"""The panel runners, wiring only: made-up measures in place of the network, so nothing here shows what it does."""
from __future__ import annotations

import math

import numpy as np
import pytest

from adapters import shi2021_panels as P

CFG = {"n_runs": 6, "run_ms": 1500, "workers": 2}


def fake(monkeypatch, value):
    def simulate(config, seed, **inputs):
        noise = 1e-3 * np.random.default_rng(seed).random()
        row = {f"{p}_{k}": value(p, k, inputs) + noise for p in ("stn", "gpe") for k in (*P.MEASURES, "rate")}
        return row | {"gpe_spikes": 0.0 if inputs.get("i_str_gpe") == -16 else 7.0, "gpe_active": 10.0}
    monkeypatch.setattr(P, "simulate", simulate)


def table(series, name="derived"):
    return dict(zip(series[name]["x"], series[name]["y"]))


def test_silent(monkeypatch):
    fake(monkeypatch, lambda p, k, i: 1.0)
    d = table(P.silent(CFG, 0))
    assert d["gpe_spikes_at_-16"] == 0 and d["min_active_gpe_cells_at_0"] == 10 and d["runs_with_gpe_spikes_at_-16"] == 0
    assert "str-14/gpe_rate" in table(P.silent({**CFG, "extra": [-14]}, 0), "features")


def test_indirect_reads_a_made_up_sweep(monkeypatch):
    def value(p, k, i):
        x = -i["i_str_gpe"]
        if k == "peak":
            return 0.01 * x if p == "gpe" else 0.0
        return 0.01 * x + (0.2 * max(x - 12, 0) if p == "stn" else 0.1)
    fake(monkeypatch, value)
    out = P.indirect({**CFG, "levels": list(range(0, -15, -1))}, 0)
    d = table(out)
    assert all(d[f"{p}_{m}_rise"] == pytest.approx(0.14 + (0.4 if p == "stn" else 0)) for p in P.SCORED for m in ("ss", "sv"))
    assert d["stn_ss_bend"] == pytest.approx(0.2)
    assert d["gpe_peak_passes_0.1_at"] == -10 and math.isnan(d["stn_peak_passes_0.1_at"])     # noise tips 0.1 over
    assert d["gpe_over_stn_oi"] > 0 and out["gpe_ss"]["x"][0] == 0
    with pytest.raises(ValueError):
        P.indirect({**CFG, "levels": [0, -6, -14]}, 0)


def test_cortex_needs_every_frequency(monkeypatch):
    def value(p, k, i):
        up = i["g_min"] * (-1 if i["cortex_hz"] == 5 and k == "sv" else 1)
        return up + (0.5 if p == "stn" else 0) + i["cortex_hz"] / 1000
    fake(monkeypatch, value)
    d = table(P.cortex({**CFG, "levels": [0.2, 1.2]}, 0))
    assert d["stn_ss_rise"] == pytest.approx(1.0) and d["gpe_sv_rise"] == pytest.approx(-1.0)
    assert d["stn_over_gpe_ss"] == pytest.approx(0.5) and d["gpe_oi_gamma_over_theta"] == pytest.approx(0.055)


def test_first_above_stops_at_an_undefined_level():
    assert P.first_above([0, -1, -2], [0.0, 0.2, 0.3], 0.1) == -1
    assert math.isnan(P.first_above([0, -1, -2], [0.0, math.nan, 0.3], 0.1))


def test_silence_counts_only_beside_a_control_that_fires(monkeypatch):
    row = {f"{p}_{m}": 0.0 for p in P.SCORED for m in P.MEASURES} | {"gpe_spikes": 0.0, "gpe_active": 0.0, "gpe_rate": 0.0}
    monkeypatch.setattr(P, "simulate", lambda *a, **k: row)
    assert math.isnan(table(P.silent(CFG, 0))["gpe_spikes_at_-16"])


def test_lower_bound():
    assert P.lower_bound(np.zeros(5)) == 0 and math.isnan(P.lower_bound(np.array([1.0, np.nan, 2.0])))
    assert P.lower_bound(np.array([1.0, 2.0, 3.0])) == pytest.approx(2 - 4.302653 / math.sqrt(3), rel=1e-6)


def test_simulate_scores_a_recording(monkeypatch):
    """A made-up plant: all cells share a 5 Hz sine and fire together once a period, plus one spike before 500 ms."""
    t = 0.1 * np.arange(1, 15001)

    class Fake:
        def __init__(self, config, seed):
            assert config == {"i_str_gpe": -2.0, "u_reading": "jump"}
        reset = step = lambda self, *a: None

        def voltages(self, p):
            return np.tile(-60 + 10 * np.sin(2 * np.pi * 5 * t / 1000), (10, 1))

        def spike_times(self, p):
            return [np.array([100.0, 602.0, 802.0, 1002.0, 1202.0, 1402.0])] * 10
    monkeypatch.setattr(P, "ShiPlant", Fake)
    r = P.simulate({**CFG, "u_reading": "jump"}, 0, i_str_gpe=-2.0)
    assert r["gpe_spikes"] == 50 and r["gpe_rate"] == 5.0 and r["stn_active"] == 10
    assert all(r[f"stn_{m}"] == pytest.approx(1.0) for m in P.MEASURES)


def test_a_silent_population_has_no_measures(monkeypatch):
    """Ten silent cells that share a slow decay would otherwise score as perfectly synchronous."""
    class Fake:
        def __init__(self, *a): pass
        reset = step = lambda self, *a: None
        def voltages(self, p): return np.tile(-60 + 3 * np.exp(-np.arange(15000) / 6670), (10, 1))
        def spike_times(self, p): return [np.array([100.0] if p == "gpe" else [100.0, 900.0])] * 10
    monkeypatch.setattr(P, "ShiPlant", Fake)
    r = P.simulate(CFG, 0)
    assert all(math.isnan(r[f"gpe_{m}"]) for m in P.MEASURES) and r["stn_sv"] == pytest.approx(1.0)


def test_unknown_config_keys_are_refused():
    with pytest.raises(ValueError):
        P.silent({**CFG, "nonsense": 1}, 0)
