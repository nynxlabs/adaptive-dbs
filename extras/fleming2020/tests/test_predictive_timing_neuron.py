# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The NEURON check of the low-power timing run: its rule, and every step on the fake model process."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from extras.fleming2020 import burst_runs as br
from extras.fleming2020 import plant as plant_mod
from extras.fleming2020 import predictive_timing_neuron as pn

FAKE = Path(__file__).resolve().parent / "fake_driver.py"
SIGNAL = ((0.0, 0.245), (6100.0, 0.225), (6400.0, 0.245), (8199.1, 0.225), (8499.1, 0.245), (39000.0, 0.225))
LIM = {"gpu_mean": 10.3, "needed": 5.8, "allowed": 7.1}


@pytest.mark.parametrize("neuron, want", [
    ((10.0, 11.0), "agrees"),
    ((5.0, 7.0), "agrees"),
    ((5.0, 6.0), "unclear"),       # above 0 twice, but no more than noise could give
    ((-1.0, 15.0), "unclear"),     # one seed the other way
    ((17.0, 18.5), "unclear"),     # the right way, but too far above the GPU
    ((3.0, 3.0), "disagrees"),     # more than 7.1 below the GPU
    ((-2.0, 1.0), "disagrees"),
])
def test_reading(neuron, want):
    assert pn.reading(np.array(neuron), LIM) == want


def test_verdict():
    assert pn.verdict(["agrees", "agrees"]) == "agrees"
    assert pn.verdict(["agrees", "unclear"]) == "unclear"
    assert pn.verdict(["unclear", "disagrees"]) == "disagrees"


def test_limits_are_the_formula_in_the_rule():
    x = pn.limits(np.arange(20.0))
    sd = np.arange(20.0).std(ddof=1)
    assert np.isclose(x["needed"], 2.0930 * sd * 0.5 ** 0.5, rtol=1e-4)
    assert np.isclose(x["allowed"], 2.4334 * sd * 0.55 ** 0.5, rtol=1e-4)


def test_from_run_to_judgment(tmp_path, monkeypatch):
    def fake(self, out, steady):
        return [sys.executable, str(FAKE), "--bias-schedule", json.dumps(self.bias_schedule)]
    monkeypatch.setattr(plant_mod.FlemingPlant, "driver_command", fake)
    monkeypatch.setattr(plant_mod.FlemingPlant, "steady_state_file", lambda self: tmp_path / "ss.bin")
    monkeypatch.setattr(br, "burst_schedule", lambda seed: SIGNAL)
    rng, amp = np.random.default_rng(0), {"off": 0.0, "on_time": 1.5, "constant": 1.1, "blind": 1.3}
    got = {(p, s): (np.where(rng.random(1500) < 0.9, a, 0.0), 1.0 - a / 4 + 0.01 * rng.random(1500))
           for p, a in amp.items() for s in range(450, 470)}
    windows = {s: (20, 1480) for s in range(450, 470)}
    monkeypatch.setattr(pn, "twin", lambda *a: (got, windows))
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="isn't there"):
        pn.main(["judge", "--out", str(out)])
    for s in pn.SEEDS:
        for p in pn.PATTERNS:
            pn.main(["run", "--pattern", p, "--seed", str(s), "--out", str(out)])
    pn.main(["judge", "--out", str(out)])
    v = json.loads((out / "verdict.json").read_text())
    assert v["verdict"] in ("agrees", "unclear", "disagrees") and len(v["on_time_minus"]["blind"]["neuron"]) == 2
    with pytest.raises(SystemExit, match="judged already"):
        pn.main(["judge", "--out", str(out)])
    (out / "verdict.json").unlink()

    def refuses(path, change, why):
        """A changed copy of a finished run's file is refused; the file is put back."""
        text = path.read_text()
        d = json.loads(text)
        change(d)
        path.write_text(json.dumps(d))
        with pytest.raises(SystemExit, match=why):
            pn.main(["judge", "--out", str(out)])
        path.write_text(text)
    blind = out / f"{pn.run_id('blind', 1)}.json"
    refuses(blind, lambda d: d["steps"]["beta_end"].__setitem__(3, float("nan")), "aren't numbers")
    refuses(blind, lambda d: d["plant"]["identity"].update(model_sha256="x"), "other model code")
    refuses(blind.with_suffix(".history.json"), lambda d: next(h for h in d if h["bias_switches"])["bias_switches"].pop(), "burst signal")
    got["blind", 451][0][700] = 0.7           # a run that didn't play the GPU's amplitudes is refused
    with pytest.raises(SystemExit, match="amplitudes"):
        pn.main(["judge", "--out", str(out)])
