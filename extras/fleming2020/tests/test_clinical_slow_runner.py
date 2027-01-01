# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The slow-beta study from the rules to the score, with the twin replaced by a made-up LFP."""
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
    path = ROOT / "extras/fleming2020/twin/studies/clinical_slow.py"
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("clinical_slow_study", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = []

    def simulate(a, cr, copies, key, drive):
        json.dumps(key)
        assert set(drive) == {s for s, _ in copies}
        seen.append((key["name"], len(copies), key))
        n = int(round(a.duration_s / 0.02))
        # a 26 Hz wave whose size follows the drive, less of it the stronger the pulses
        t = np.arange(4040 + 40 * n) / 2000 - 2.02
        up = np.stack([np.asarray(drive[s][1])[np.searchsorted(np.asarray(drive[s][0]) - a.ss_ms - 2020, 1000 * t, side="right") - 1]
                       > 0.23 for s, _ in copies])
        x = np.where(up, 5e-4, 1.6e-4) * np.stack(
            [np.sin(2 * np.pi * 26 * t + s) * (1 + 0.1 * np.random.default_rng(s).normal(size=len(t))) for s, _ in copies])
        i = [0]

        def take(m, amp):
            lfp = x[:, i[0]:i[0] + m] / (1 + np.asarray(amp)[:, None] ** 2)
            i[0] += m
            return {"lfp": lfp, "beta": np.abs(lfp).mean(1)}
        recs = cr.run_batch(lambda: take(4040, np.zeros(len(copies))), lambda amp: take(40, amp),
                            [c for _, c in copies], a.duration_s)
        return recs, {"wall_s": 1.0, "resumed": False, "call_s_median": 2.55}, lambda: None

    def schedule(levels, ss_ms):
        return (np.array([0.0] + [ss_ms + 2020 + 1000 * t for t, _ in levels[1:]]), np.array([0.245 if up else 0.225 for _, up in levels]))
    monkeypatch.setattr(mod.base, "simulate", simulate)
    monkeypatch.setattr(mod.base, "git", lambda path, *args: "" if args[0] == "status" else "abc")
    monkeypatch.setattr(mod, "_schedule", schedule)
    monkeypatch.setattr(mod.bursts, "pulse_weights", lambda n: np.where(np.arange(n) % 5 < 3, 3.0, 2.0))
    mod.seen = seen
    return mod


def test_from_the_rules_to_the_score(study, tmp_path):
    def go(step):
        study.main([step, "--root", str(ROOT), "--out", str(tmp_path)])

    def saved(name):
        return json.loads((tmp_path / f"{name}.json").read_text())
    with pytest.raises(SystemExit, match="rules.json is missing"):
        go("match")
    go("rules")
    meta = (tmp_path / "rules.json").read_text()
    (tmp_path / "rules.json").write_text(json.dumps({**json.loads(meta), "root_dirty": True}))
    with pytest.raises(SystemExit, match="uncommitted files"):
        go("match")
    (tmp_path / "rules.json").write_text(meta)
    go("match")
    assert [x[:2] for x in study.seen] == [("slow-rules", 60), ("slow-match", 80)]
    assert set(study.seen[1][2]["inputs"]) == {"rules.json", "rules.npz"} and study.seen[0][2]["inputs"] == {}
    with pytest.raises(SystemExit, match="done already"):
        go("match")
    go("score")
    res = saved("score")
    assert res["drive"]["works"] and res["lead_in_difference"] == 0 and set(res["rules"]) == {"little", "dual"}
    for name, r in res["rules"].items():
        assert r["power_minus"]["constant"]["mean"] == pytest.approx(0, abs=1e-9)
        assert r["power_minus"]["replay"]["mean"] == pytest.approx(0, abs=1e-9)      # every trace used once
        assert r["amplitude_mean"]["high"] > r["amplitude_mean"]["low"], name         # the rules follow the slow change
    with pytest.raises(SystemExit, match="done already"):
        go("score")
    (tmp_path / "score.json").unlink()
    with np.load(tmp_path / "match.npz") as z:
        arr = {k: z[k] for k in z.files}
    arr["amplitude"][3, 7] += 1e-6
    np.savez(tmp_path / "match.npz", **arr)
    with pytest.raises(SystemExit, match="constant_little/643"):
        go("score")


def test_the_smoke_check(study, tmp_path):
    for part in ("whole", "stopped"):
        study.main(["smoke", "--root", str(ROOT), "--out", str(tmp_path / part)])

    def check():
        (tmp_path / "smoke-check.json").unlink(missing_ok=True)
        study.main(["smoke-check", "--root", str(ROOT), "--out", str(tmp_path)])
        return json.loads((tmp_path / "smoke-check.json").read_text())
    with pytest.raises(SystemExit):       # never stopped
        check()
    meta = json.loads((tmp_path / "stopped/smoke.json").read_text())
    (tmp_path / "stopped/smoke.json").write_text(json.dumps({**meta, "resumed": True}))
    res = check()
    assert res["ok"] and all(res["same"].values()) and 5 < res["full_run_gpu_hours"] < 7.6
    whole = json.loads((tmp_path / "whole/smoke.json").read_text())
    (tmp_path / "whole/smoke.json").write_text(json.dumps({**whole, "call_s_median": 3.6}))
    with pytest.raises(SystemExit, match="didn't pass"):      # over the GPU-hours
        check()
    (tmp_path / "whole/smoke.json").write_text(json.dumps(whole))
    with np.load(tmp_path / "stopped/smoke.npz") as z:
        arr = {k: z[k] for k in z.files}
    arr["beta_arv"][0, -1] += 1e-12
    np.savez(tmp_path / "stopped/smoke.npz", **arr)
    with pytest.raises(SystemExit, match="didn't pass"):
        check()
