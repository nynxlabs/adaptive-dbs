# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The Biswas & An 2024 entry without a panel file: its settings, and the table over saved runs."""
from types import SimpleNamespace

import pytest

from adapters.scenarios import biswas2024 as core
from extras.fleming2020 import biswas2024_panel as panel


def test_default_settings_build_every_controller():
    labels = core.labels_of(panel.SETTINGS)
    assert labels == ["off", "open_loop", "onoff_lif", "dual_lif", "dual_lif_reset"]
    made = {lab: core.make_controller(lab, panel.SETTINGS) for lab in labels}
    assert (made["dual_lif"].decrease, made["dual_lif_reset"].decrease) == ("ramp", "reset")
    assert made["onoff_lif"].to_uV == 1000


def test_table_gives_mean_and_sd_over_seeds(monkeypatch):
    monkeypatch.setattr(core, "run_one", lambda lab, cfg, s, factory, load_only: SimpleNamespace(
        complete=True, seed=s, plant={"identity": 1}))
    monkeypatch.setattr(core, "measures", lambda runs: {lab: {m: float(r.seed) for m in panel.TABLE} for lab, r in runs.items()})
    out = panel.table(panel.SETTINGS, panel._seeds("1-3"))
    assert set(out) == set(panel.TABLE) and out["power_pct_pulse"]["dual_lif"] == (2.0, 1.0)


def test_table_refuses_runs_of_two_circuit_versions(monkeypatch):
    monkeypatch.setattr(core, "run_one", lambda lab, cfg, s, factory, load_only: SimpleNamespace(
        complete=True, seed=s, plant={"identity": s}))
    monkeypatch.setattr(core, "measures", lambda runs: {})
    with pytest.raises(SystemExit, match="different versions"):
        panel.table(panel.SETTINGS, [1, 2])


def test_table_refuses_a_missing_run(monkeypatch):
    monkeypatch.setattr(core, "run_one", lambda lab, cfg, s, factory, load_only: None)
    with pytest.raises(SystemExit, match="seed 4: no finished run of off"):
        panel.table(panel.SETTINGS, [4])
