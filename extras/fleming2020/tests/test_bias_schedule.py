# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The stepping plant's bias schedule plays the linked model's burst signals step for step as the GPU twin does."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
VENV, TWIN = HERE / ".venv" / "bin" / "python", HERE / "twin" / ".venv" / "bin" / "python"
sys.path.insert(0, str(HERE.parents[1]))
from extras.fleming2020 import burst_runs as br  # noqa: E402
from extras.fleming2020 import siddique2026_neuron as nc  # noqa: E402
from extras.fleming2020.plant import FlemingPlant, check_bias_schedule  # noqa: E402

installed = pytest.mark.skipif(not (VENV.exists() and TWIN.exists() and (HERE / ".upstream").exists()),
                               reason="needs the model's and the twin's environments (install.sh, uv sync in twin/)")

TWIN_ROWS = """
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/studies"]
import numpy as np, siddique2026 as sd
from fleming_twin import batch
class T: B, n = 10, 600000
t = T(); batch.Twin.set_bias_schedule(t, [sd.burst_schedule(sd.burst_signal(s), sd.bw.HIGH_NA, 38020.0) for s in range(10)])
np.savez(sys.argv[2], rows=batch.Twin._bias_rows(t, 3202000), times=np.array(json.dumps([[list(map(float, x)) for x in sd.burst_schedule(sd.burst_signal(s), sd.bw.HIGH_NA, 38020.0)] for s in range(10)])))
"""


@installed
def test_every_step_carries_the_twins_bias(tmp_path):
    subprocess.run([TWIN, "-I", "-c", TWIN_ROWS, HERE / "twin", tmp_path / "twin.npz"], check=True, env={"JAX_PLATFORMS": "cpu", "PATH": ""})
    z = np.load(tmp_path / "twin.npz")
    mine = {str(s): nc.burst_schedule(s) for s in range(10)}
    for s, (t, v) in enumerate(json.loads(str(z["times"]))):
        assert mine[str(s)] == br.burst_schedule(s) == tuple(zip(t, v))     # every runner reads the same signal
    (tmp_path / "s.json").write_text(json.dumps(mine))
    subprocess.run([VENV, "-I", HERE / "tests" / "bias_schedule_neuron.py", tmp_path / "s.json", tmp_path / "nrn.npz"], check=True)
    n = np.load(tmp_path / "nrn.npz")
    for s in range(10):
        got, want = n[f"i_{s}"], z["rows"][:, s]
        assert abs(len(got) - len(want)) <= 1 and len(got) > 3_201_000
        m = min(len(got), len(want))
        assert np.array_equal(got[:m], want[:m]), np.flatnonzero(got[:m] != want[:m])[:5]
        assert len(n[f"log_{s}"]) == sum(0 < t < 38019.985 for t, _ in mine[str(s)])


def test_schedules_are_checked():
    ok = ((0.0, 0.245), (6100.0, 0.225))
    assert check_bias_schedule(ok) == ok
    for bad in ((), ((1.0, 0.2),), ((0.0, 0.2), (0.01, 0.3)), ((0.0, 0.2), (5.0, 2.0)), ((0.0, float("nan")),)):
        with pytest.raises(ValueError):
            check_bias_schedule(bad)
    with pytest.raises(ValueError):
        FlemingPlant(0, ((0.0, "low"),), bias_schedule=ok)
    a, b, c = FlemingPlant(0), FlemingPlant(0, bias_schedule=ok), FlemingPlant(0, bias_schedule=((0.0, 0.245),))
    assert len({json.dumps(p.identity) for p in (a, b, c)}) == 3 and not b.accepts_identity(a.identity)


@installed
def test_the_schedule_reaches_the_model_process():
    a, b = FlemingPlant(0), FlemingPlant(0, bias_schedule=((0.0, 0.245), (6100.0, 0.225)))
    assert "--bias-schedule" in b.driver_command(Path("o"), Path("s")) and "--bias-schedule" not in a.driver_command(Path("o"), Path("s"))


@pytest.mark.parametrize("runner", [nc, br])
def test_the_judge_refuses_a_signal_played_wrong(tmp_path, monkeypatch, runner):
    signal = ((0.0, 0.245), (6100.0, 0.225), (9000.4, 0.245), (39000.0, 0.225))
    monkeypatch.setattr(runner, "burst_schedule", lambda seed: signal)
    good = [[6100.0, 0.225, 6100.0000001], [9000.4, 0.245, 9000.3999999]]
    f = tmp_path / "h.json"

    def check(rows):
        f.write_text(json.dumps([{"bias_switches": rows[:1]}, {"bias_switches": rows[1:]}]))
        runner.check_bursts_played(f, 0)
    check(good)
    for bad in (good[:1], good + [good[1]], [good[0], [9000.4, 0.225, 9000.4]], [good[0], [9000.4, 0.245, 9000.41]]):
        with pytest.raises(SystemExit):
            check(bad)
