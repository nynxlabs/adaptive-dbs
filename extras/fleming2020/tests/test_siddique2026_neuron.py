# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The NEURON row check from end to end on the fake model process: every run, proof, gate and judgment goes through
the real FlemingPlant, controller pairing, runner and checkpoints. Only the simulator is made up."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from adapters.pairing import Adapter  # noqa: E402
from adapters.scenarios import siddique2026 as sq  # noqa: E402
from extras.fleming2020 import plant as plant_mod  # noqa: E402
from extras.fleming2020 import siddique2026_neuron as nc  # noqa: E402

FAKE = Path(__file__).resolve().parent / "fake_driver.py"
SIGNAL = ((0.0, 0.245), (6100.0, 0.225), (6400.0, 0.245), (8199.1, 0.225), (8499.1, 0.245), (9239.1, 0.225), (9539.1, 0.245), (39000.0, 0.225))


@pytest.mark.parametrize("label", sq.LABELS)
def test_every_controller_fits_the_plant(label):
    Adapter(sq.make_controller(label), plant_mod.FlemingPlant(0))     # refuses a mismatched pair


def test_rehearsal(tmp_path, monkeypatch):
    def fake(self, out, steady):
        return [sys.executable, str(FAKE)] + (["--bias-schedule", json.dumps(self.bias_schedule)] if self.bias_schedule else [])
    monkeypatch.setattr(plant_mod.FlemingPlant, "driver_command", fake)
    monkeypatch.setattr(plant_mod.FlemingPlant, "steady_state_file", lambda self: tmp_path / "ss.bin")
    monkeypatch.setattr(nc, "burst_schedule", lambda seed: SIGNAL)
    out, saved, twin = tmp_path / "out", tmp_path / "saved", tmp_path / "twin"
    out.mkdir()
    common = ["--out", str(out), "--saved", str(saved)]
    for s in nc.SEEDS:
        for label in ("off", "open_loop"):
            nc._run(label, "constant", s, 30.0, f"biswas30s-high-{label}-s{s}", saved, None)
            nc.main(["reuse", "--label", label, "--seed", str(s), *common])
        for label in ("silif", "onoff", "dual"):
            nc.main(["run", "--label", label, "--arm", "constant", "--seed", str(s), "--out", str(out)])

    def fake_twin(arm):
        """16 seeds that equal NEURON's seed 0."""
        runs = {lab: nc.load_result(p if (p := out / f"{nc.run_id(lab, arm, 0)}.json").exists() else nc.saved_path(saved, lab, 0)) for lab in nc.ITEMS}
        d = twin / arm / "seeds0-15"
        d.mkdir(parents=True)
        keys = [(lab, s) for lab in runs for s in range(16)]
        np.savez(d / "table.npz", labels=np.array([f"{lab}/{s}/{arm}" for lab, s in keys]),
                 amp=np.array([runs[lab].steps["delivered_mA"] for lab, _ in keys], float),
                 beta_end=np.array([runs[lab].steps["beta_end"] for lab, _ in keys], float))
        return str(twin / arm)

    with pytest.raises(SystemExit):
        nc.main(["run", "--label", "off", "--arm", "bursts", "--seed", "0", "--out", str(out)])   # locked
    nc.main(["judge", "--set", "1", "--twin", fake_twin("constant"), *common])
    first = json.loads((out / "verdict-set1.json").read_text())
    assert first["verdict"] == "agrees"
    for what in nc.PROOFS:
        nc.main(["prove", "--what", what, "--seed", "0", *common])
    for label in ("off", "open_loop", "onoff", "dual", "silif"):
        for s in nc.SEEDS:
            nc.main(["run", "--label", label, "--arm", "bursts", "--seed", str(s), "--out", str(out)])
    nc.main(["judge", "--set", "2", "--twin", fake_twin("bursts"), *common])
    second = json.loads((out / "verdict-set2.json").read_text())
    nc.main(["judge", "--set", "2-silif", "--twin", str(twin / "bursts"), *common])
    alone = json.loads((out / "verdict-set2-silif.json").read_text())
    assert alone["rows"] == {k: v for k, v in second["rows"].items() if k.startswith("silif")} and alone["verdict"] == "agrees"
    (tmp_path / "half").mkdir()      # without SiLIF's runs, the baseline rows are judged the same, at set 2's limits
    for s in nc.SEEDS:
        (out / f"{nc.run_id('silif', 'bursts', s)}.json").rename(tmp_path / "half" / f"{s}.json")
    nc.main(["judge", "--set", "2-baselines", "--twin", str(twin / "bursts"), *common])
    base = json.loads((out / "verdict-set2-baselines.json").read_text())
    assert base["rows"] == {k: v for k, v in second["rows"].items() if not k.startswith("silif")}
    assert base["near_paper"] == second["near_paper"] and base["verdict"] == "agrees"
    for s in nc.SEEDS:
        (tmp_path / "half" / f"{s}.json").rename(out / f"{nc.run_id('silif', 'bursts', s)}.json")
    assert second["verdict"] == "agrees" and len(second["near_paper"]) == 6
    # a burst log that misses a switch is refused
    h = out / f"{nc.run_id('dual', 'bursts', 1)}.history.json"
    rows = json.loads(h.read_text())
    next(r for r in rows if r["bias_switches"])["bias_switches"].pop()
    h.write_text(json.dumps(rows))
    with pytest.raises(SystemExit):
        nc.main(["judge", "--set", "2", "--twin", str(twin / "bursts"), *common])
