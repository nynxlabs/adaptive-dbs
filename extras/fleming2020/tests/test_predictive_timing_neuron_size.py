# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Four more NEURON seeds of the low-power timing win: the rule, and every step on the fake model process."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from extras.fleming2020 import burst_runs as br
from extras.fleming2020 import plant as plant_mod
from extras.fleming2020 import predictive_timing_neuron as pn
from extras.fleming2020 import predictive_timing_neuron_size as ps

FAKE = Path(__file__).resolve().parent / "fake_driver.py"
SIGNAL = ((0.0, 0.245), (6100.0, 0.225), (6400.0, 0.245), (8199.1, 0.225), (8499.1, 0.245), (20000.0, 0.225), (39000.0, 0.225))


@pytest.mark.parametrize("seeds, want, spread", [
    ((6.0, 8.0, 9.0, 7.0), "holds", "gpu"),
    ((1.0, 5.0, 4.0, 4.0), "unclear", "gpu"),           # 3.5: above the margin, but the interval reaches below 0
    ((2.0, 3.0, 2.0, 4.0), "doesn't hold", "gpu"),      # 2.75
    ((-8.0, -5.0, -6.0, -7.0), "doesn't hold", "gpu"),
    ((-4.0, 14.0, 2.0, 18.0), "unclear", "own"),        # 7.5, but the seeds are all over the place
    ((-9.0, 9.0, -4.0, 12.0), "unclear", "own"),        # 2, but the interval still reaches the first check's 7.6
])
def test_rule(seeds, want, spread):
    r = ps.interval(np.array(seeds), 3.92, 20)
    assert ps.verdict(r, 7.6) == want and r["spread"] == spread


def test_interval_is_the_formula_in_the_rule():
    r = ps.interval(np.array([7.0, 8.0, 9.0, 8.0]), 3.9187, 20)
    assert np.allclose(r["ci95"], [8 - 4.101, 8 + 4.101], atol=1e-3) and np.isclose(r["own_sd_limit"], 6.930, atol=1e-3)
    assert np.allclose(r["ci95_own_spread"], [8 - 3.18245 * r["own_sd"] / 2, 8 + 3.18245 * r["own_sd"] / 2], atol=1e-4)


def test_new_signals():
    assert [s % 10 + 1 for s in ps.SEEDS] == [3, 4, 5, 6] == [g % 10 + 1 for g in ps.GPU_SEED.values()]
    if (br.HERE / ".upstream" / "burst_times_3.txt").exists():
        assert all(br.burst_schedule(s) == br.burst_schedule(g) for s, g in ps.GPU_SEED.items())


@pytest.mark.skipif(not (pn.TWIN / "table.npz").exists(), reason="the GPU run isn't here")
def test_the_lead_on_the_gpu_run_is_the_scored_one():
    gpu, windows = pn.twin()
    d = {g: ps.leads(*(gpu[p, g][1] for p in ("on_time", "blind", "off")), ps.parts(g, w)) for g, w in windows.items()}
    want = json.loads((pn.TWIN.parent / "score.json").read_text())["contrasts"]["on_time-blind"]
    for part, name in (("whole", "whole"), ("bursts", "@bursts"), ("gaps", "@gaps")):
        assert np.isclose(np.mean([x[part] for x in d.values()]), want[name]["mean"], atol=1e-6)


def test_from_run_to_judgment(tmp_path, monkeypatch):
    def fake(self, out, steady):
        return [sys.executable, str(FAKE), "--bias-schedule", json.dumps(self.bias_schedule)]
    monkeypatch.setattr(plant_mod.FlemingPlant, "driver_command", fake)
    monkeypatch.setattr(plant_mod.FlemingPlant, "steady_state_file", lambda self: tmp_path / "ss.bin")
    monkeypatch.setattr(br, "burst_schedule", lambda seed: SIGNAL)
    rng = np.random.default_rng(0)
    got = {(p, s): (np.where(rng.random(1500) < 0.9, a, 0.0), 1.0 - a / 4 + 0.01 * rng.random(1500))
           for p, a in {"off": 0.0, "on_time": 1.5, "blind": 1.3}.items() for s in range(450, 470)}
    monkeypatch.setattr(pn, "twin", lambda *a: (got, {s: (20 + 10 * (s - 450), 1480 - s) for s in range(450, 470)}))
    out, first = tmp_path / "out", tmp_path / "first"
    first.mkdir()
    (first / "verdict.json").write_text(json.dumps({"on_time_minus": {"blind": {"neuron": [5.9, 9.3]}}}))
    args = ["--out", str(out), "--first", str(first)]
    for s in ps.SEEDS:
        for p in ps.PATTERNS:
            if (p, s) == ("blind", 205):
                with pytest.raises(SystemExit, match="isn't there"):
                    ps.main(["judge", *args])
            ps.main(["run", "--pattern", p, "--seed", str(s), *args])
    ps.main(["judge", *args])
    v = json.loads((out / "verdict.json").read_text())
    assert v["all_six_including_the_two_already_seen"]["seeds"] == [5.9, 9.3, *v["four_new_seeds"]["seeds"]]
    for i, s in enumerate(ps.SEEDS):          # each seed is read over its own GPU copy's window
        on, blind, off = (np.array(json.loads((out / f"{ps.run_id(p, s)}.json").read_text())["steps"]["beta_end"]) for p in ("on_time", "blind", "off"))
        k = slice(20 + 10 * (s - 202 + 2) + 6, 1480 - (s + 250) + 6)
        assert np.isclose(v["four_new_seeds"]["seeds"][i], 100 * (blind[k].mean() - on[k].mean()) / off[k].mean())
    with pytest.raises(SystemExit, match="judged already"):
        ps.main(["judge", *args])
    (out / "verdict.json").unlink()

    def refuses(path, change, why):
        text = path.read_text()
        x = json.loads(text)
        change(x)
        path.write_text(json.dumps(x))
        with pytest.raises(SystemExit, match=why):
            ps.main(["judge", *args])
        path.write_text(text)
    r = out / f"{ps.run_id('blind', 203)}.json"
    refuses(r, lambda x: x["steps"]["beta_end"].__setitem__(3, float("nan")), "aren't numbers")
    refuses(r, lambda x: x["steps"]["delivered_mA"].__setitem__(3, 0.7), "amplitudes")
    refuses(r, lambda x: x["plant"]["identity"].update(model_sha256="x"), "other model code")
    refuses(r.with_suffix(".history.json"), lambda x: next(h for h in x if h["bias_switches"])["bias_switches"].pop(), "burst signal")
