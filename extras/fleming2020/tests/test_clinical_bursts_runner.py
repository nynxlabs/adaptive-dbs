# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The burst study from calibration to score, with the twin replaced by a made-up LFP."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def study(monkeypatch):
    path = ROOT / "extras/fleming2020/twin/studies/clinical_bursts.py"
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("clinical_bursts_study", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = []

    def simulate(a, cr, copies, key, drive):
        from scipy.signal import butter, sosfilt
        json.dumps(key)
        assert set(drive) == {s for s, _ in copies}
        seen.append((key["name"], len(copies)))
        n = 4040 + int(round(a.duration_s * 2000))
        sos = butter(2, [24, 28], btype="bandpass", fs=2000, output="sos")
        x = np.stack([sosfilt(sos, np.random.default_rng(s).normal(size=n)) for s, _ in copies])
        i = [0]

        def take(m, amp):
            lfp = x[:, i[0]:i[0] + m] / (1 + np.asarray(amp)[:, None] ** 2)
            i[0] += m
            return {"lfp": lfp, "beta": np.abs(lfp).mean(1)}
        recs = cr.run_batch(lambda: take(4040, np.zeros(len(copies))), lambda amp: take(40, amp),
                            [c for _, c in copies], a.duration_s)
        return recs, {"wall_s": 1.0, "resumed": False, "call_s_median": 1.0}, lambda: None
    monkeypatch.setattr(mod.base, "simulate", simulate)
    monkeypatch.setattr(mod.base, "git", lambda path, *args: "" if args[0] == "status" else "abc")
    monkeypatch.setattr(mod, "drives", lambda seeds, duration_s, ss_ms=6000.0: {s: ([0.0], [0.245]) for s in seeds})
    monkeypatch.setattr(mod, "drive_high", lambda seeds, d: {s: np.arange(int(round(d / 0.02))) % 40 < 25 for s in seeds})
    monkeypatch.setattr(mod, "pulse_weights", lambda n: np.where(np.arange(n) % 5 < 3, 3.0, 2.0))
    monkeypatch.setattr(mod, "signal_of", lambda seeds: {s: s % 10 + 1 for s in seeds})
    mod.seen = seen
    return mod


def test_every_step_from_calibration_to_score(study, tmp_path):
    def go(step):
        study.main([step, "--root", str(ROOT), "--out", str(tmp_path)])

    def saved(name):
        return json.loads((tmp_path / f"{name}.json").read_text())
    with pytest.raises(SystemExit, match="calibrate.json is missing"):
        go("rules")
    for step in study.STEPS:
        go(step)
    assert dict(study.seen) == {"bursts-calibrate": 30, "bursts-ladder": 80, "bursts-refine": 50, "bursts-rules": 60, "bursts-match": 80}
    assert not set(saved("calibrate")["seeds"]) & set(saved("rules")["seeds"])
    with pytest.raises(SystemExit, match="done already"):
        go("match")
    source = {int(k): v for k, v in saved("match")["source"].items()}
    assert sorted(source.values()) == sorted(source) and all((s - t) % 10 for s, t in source.items())   # another signal
    go("score")
    res = saved("score")
    assert set(res["rules"]) == {"little", "dual"} and res["lead_in_difference"] == 0
    for r in res["rules"].values():
        assert r["power_minus"]["constant"]["mean"] == pytest.approx(0, abs=1e-9)
        assert r["power_minus"]["replay"]["mean"] == pytest.approx(0, abs=1e-9)      # every trace used once
        assert r["verdict"] in ("better", "worse", "unclear")
    with pytest.raises(SystemExit, match="done already"):
        go("score")
    (tmp_path / "score.json").unlink()
    # a crash in the middle of saving leaves files of the step behind: the key that finds the checkpoint must not move
    calls, real = [], study.base.simulate
    study.base.simulate = lambda a, cr, copies, key, drive: calls.append(key) or real(a, cr, copies, key, drive)
    meta = (tmp_path / "match.json").read_text()
    for leftover in (True, False):
        (tmp_path / "match.json").unlink(missing_ok=True)
        if not leftover:
            (tmp_path / "match.npz").unlink()
        go("match")
    assert calls[0] == calls[1] and set(calls[0]["inputs"]) >= {"rules.npz", "calibrate.json"}
    assert json.loads(meta)["source"] == saved("match")["source"]
    with np.load(tmp_path / "match.npz") as z:
        arr = {k: z[k] for k in z.files}
    arr["amplitude"][3, 7] += 1e-6
    np.savez(tmp_path / "match.npz", **arr)
    with pytest.raises(SystemExit, match="constant_little/483"):
        go("score")


def test_the_smoke_check_refuses_a_run_that_changed_after_a_stop(study, tmp_path):
    for part in ("whole", "stopped"):
        study.main(["smoke", "--root", str(ROOT), "--out", str(tmp_path / part)])
    assert study.seen == [("bursts-smoke", 100)] * 2

    def check():
        study.main(["smoke-check", "--root", str(ROOT), "--out", str(tmp_path)])
        return json.loads((tmp_path / "smoke-check.json").read_text())
    with pytest.raises(SystemExit):       # never stopped
        check()
    meta = json.loads((tmp_path / "stopped/smoke.json").read_text())
    (tmp_path / "stopped/smoke.json").write_text(json.dumps({**meta, "resumed": True}))
    (tmp_path / "smoke-check.json").unlink()
    res = check()
    assert res["ok"] and all(res["same"].values()) and res["full_run_gpu_hours"] < 7
    with np.load(tmp_path / "stopped/smoke.npz") as z:
        arr = {k: z[k] for k in z.files}
    arr["beta_arv"][0, -1] += 1e-12
    np.savez(tmp_path / "stopped/smoke.npz", **arr)
    (tmp_path / "smoke-check.json").unlink()
    with pytest.raises(SystemExit, match="didn't pass"):
        check()


def test_a_calibration_that_cant_set_the_dual_threshold_stops_the_job(study, tmp_path):
    def go(step):
        study.main([step, "--root", str(ROOT), "--out", str(tmp_path)])
    go("calibrate")
    meta = json.loads((tmp_path / "calibrate.json").read_text())
    meta["calibration"]["beta_at_max"] = meta["calibration"]["beta_at_min"]
    (tmp_path / "calibrate.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="can't be set"):
        go("ladder")
