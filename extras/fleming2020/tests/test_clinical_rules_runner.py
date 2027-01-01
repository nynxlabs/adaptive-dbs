# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The clinical-rules study script from calibration to summary, with the twin replaced by a made-up LFP."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def study(monkeypatch):
    path = ROOT / "extras/fleming2020/twin/studies/clinical_rules.py"
    spec = importlib.util.spec_from_file_location("clinical_rules_study", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def simulate(a, cr, copies, key):
        from scipy.signal import butter, sosfilt
        sos = butter(2, [24, 28], btype="bandpass", fs=2000, output="sos")
        x = np.stack([sosfilt(sos, np.random.default_rng(s).normal(size=94040)) for s, _ in copies])
        i = [0]

        def take(n, amp):
            lfp = x[:, i[0]:i[0] + n] / (1 + np.asarray(amp)[:, None] ** 2)
            i[0] += n
            return {"lfp": lfp, "beta": np.abs(lfp).mean(1)}
        recs = cr.run_batch(lambda: take(4040, np.zeros(len(copies))), lambda amp: take(40, amp),
                            [c for _, c in copies], a.duration_s)
        json.dumps(key)
        return recs, {"wall_s": 0.0}, lambda: None
    monkeypatch.setattr(mod, "simulate", simulate)
    return mod


def test_every_step_from_calibration_to_summary(study, tmp_path):
    def go(step, *args):
        study.main([step, "--root", str(ROOT), "--out", str(tmp_path), *args])

    def saved(name):
        return json.loads((tmp_path / f"{name}.json").read_text())
    cal = ("--seed-start", "400", "--seeds", "2", "--duration-s", "8")
    for step in ("calibrate", "ladder", "refine"):
        go(step, *cal)
    assert len(saved("refine")["time_on"]) == 5
    levels = [m for part in ("ladder", "refine") for m, _ in saved(part)["time_on"]]
    assert saved("refine")["chosen"]["multiple"] in levels
    with pytest.raises(SystemExit, match="calibration seeds"):
        go("run", "--seed-start", "401", "--seeds", "2", "--duration-s", "45")
    go("run", "--seed-start", "420", "--seeds", "1", "--duration-s", "45")
    with pytest.raises(SystemExit, match="exactly the seeds"):
        go("summary", "--seed-start", "420", "--seeds", "2")
    go("run", "--seed-start", "421", "--seeds", "1", "--duration-s", "45")
    with pytest.raises(SystemExit, match="done already"):
        go("run", "--seed-start", "421", "--seeds", "1", "--duration-s", "45")
    calibrated = saved("calibrate")
    (tmp_path / "calibrate.json").write_text(json.dumps({**calibrated, "root_commit": "another"}))
    with pytest.raises(SystemExit, match="another commit"):
        go("run", "--seed-start", "422", "--seeds", "1", "--duration-s", "45")
    (tmp_path / "calibrate.json").write_text(json.dumps(calibrated))
    go("summary", "--seed-start", "420", "--seeds", "2")

    # the follow-up: one more constant on the same seeds, in its own folder
    follow = tmp_path / "follow"

    def add(*args):
        study.main([args[0], "--root", str(ROOT), "--out", str(follow), "--amp-mA", "1.37", *args[1:]])
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    add("constant", "--seed-start", "420", "--seeds", "2", "--duration-s", "45")
    add("compare", "--first", str(tmp_path), "--rules", "dual", "dual_high")
    res = json.loads((follow / "compare.json").read_text())
    first = json.loads((tmp_path / "summary.json").read_text())["per_seed"]
    assert res["lead_in_difference"] == 0 and set(res["pairs"]) >= {"dual", "dual@15-22s", "dual_high@22-45s"}
    want = np.mean([m["dual"]["suppression_pct"] - n["const_1.37"]["suppression_pct"]
                    for m, n in zip(first, res["per_seed"], strict=True)])
    assert res["pairs"]["dual"]["suppression_pct"]["mean"] == pytest.approx(want)
    assert res["measured"]["power_pct"]["mean"] == pytest.approx(100 * 1.37 ** 2 / 2.5 ** 2)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}

    # the replay control: seed 420 gets 421's amplitudes and the other way round
    blind = tmp_path / "replay"
    for step in ("replay", "replay-compare"):
        study.main([step, "--root", str(ROOT), "--out", str(blind), "--first", str(tmp_path), "--duration-s", "45"])
    res = json.loads((blind / "replay-compare.json").read_text())
    assert res["source"] == {"420": 421, "421": 420} and res["lead_in_difference"] == 0
    for rule in ("little", "dual"):
        part = res["rules"][rule]
        assert part["power_difference"]["mean"] == pytest.approx(0, abs=1e-9)      # every trace used once
        want = np.mean([m[rule]["suppression_pct"] - n["replay_" + rule]["suppression_pct"]
                        for m, n in zip(first, res["per_seed"], strict=True)])
        assert part["feedback"]["mean"] == pytest.approx(want) and "ci98.3" in part["feedback"]
        assert f"{rule}@22-45s" in res["rules"]
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    for f in follow.iterdir():
        f.unlink()
    add("constant", "--seed-start", "421", "--seeds", "2", "--duration-s", "45")
    with pytest.raises(SystemExit, match="exactly the first run's seeds"):
        add("compare", "--first", str(tmp_path), "--rules", "dual")
    out = saved("summary")
    assert len(out["per_seed"]) == 2 and out["measures"]["dual"]["gain_over_constant"]["n"] == 2
    for window in ("15-22s", "22-45s"):
        assert out["measures"]["little"][f"gain_over_constant@{window}"]["n"] == 2
