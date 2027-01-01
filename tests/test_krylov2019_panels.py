"""The panel entries on made-up settings: shapes, names and the cache. No result."""
import json
import os
import signal
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
from adapters import krylov2019_panels as kp  # noqa: E402

TOY = {"repeats": 2, "settings": ["bvdp-rect-0.03"], "ppo": {"total_steps": 256, "m": 16, "episode_steps": 50},
       "toy": {"n": 10, "eps": 0.123, "protocol": {"on": 50, "steady": 60, "off": 100, "end": 120, "before": 25}}}


def test_unstimulated():
    out = kp.unstimulated({"ensembles": 1, "size_ensembles": 1, "spinup": 20.0, "duration": 60.0, "size_scale": 0.02,
                           "bvdp_eps": [0.0, 0.02, 0.03], "hr_eps": [0.2], "sizes": [500, 1000]}, 0)
    f = dict(zip(out["features"]["x"], out["features"]["y"]))
    assert {"bvdp.0.X", "bvdp.0.03.period_steps", "hr.0.2.std", "finite_size_slope", "chaotic_over_regular"} <= set(f)
    assert len(out["growth"]["y"]) == 3 and len(out["finite_size"]["y"]) == 2


def test_suppression_trains_once_and_reuses_the_files(tmp_path, monkeypatch):
    pytest.importorskip("jax")
    monkeypatch.setenv("KRYLOV2019_CACHE", str(tmp_path))
    first = kp.suppression(TOY, 0)
    files = sorted(tmp_path.iterdir())
    assert len(files) == 2 and all(f.suffix == ".npz" for f in files)
    monkeypatch.setattr(kp, "_train", None)               # any new training would fail
    assert kp.suppression(TOY, 0) == first
    f = dict(zip(first["features"]["x"], first["features"]["y"]))
    assert np.isfinite(list(f.values())).all()
    assert f["bvdp-rect-0.03.S"] == pytest.approx(np.mean(first["bvdp-rect-0.03.S"]["y"]))
    assert {"bvdp-rect-0.03.mean.S", "bvdp-rect-0.03.over_finite_size", "bvdp-rect-0.03.X0_sd"} <= set(f)
    assert len(first["bvdp-rect-0.03.reward"]["y"]) == 2


def test_the_file_name_depends_on_the_settings_and_device(monkeypatch):
    pytest.importorskip("jax")
    a = kp._setting(TOY, "bvdp-rect-0.03")
    b = kp._setting({**TOY, "ppo": {**TOY["ppo"], "lam": 0.9}}, "bvdp-rect-0.03")
    assert kp._file("x", *a, 0) != kp._file("x", *b, 0)
    here = kp._file("x", *a, 0)
    monkeypatch.setenv("KRYLOV2019_DEVICE", "gpu")
    assert kp._file("x", *a, 0) != here


@pytest.mark.parametrize("seeds", [[0], [0, 1]])
def test_a_killed_training_resumes_with_the_same_result(tmp_path, seeds):
    """SIGKILL after the second saved point, in a process of its own; then run the same call again."""
    pytest.importorskip("jax")
    # the script imports JAX before _train picks the CPU, so `go` picks it; a GPU's rounding can differ between runs
    script = """
import os, signal, sys, json
from adapters import krylov2019_panels as kp
from adapters.krylov2019_jax import Trainer
config, seeds, kill = json.loads(sys.argv[1])
kp.PIECE, saves, save = 2, [], Trainer.save
restore = Trainer.restore
def restored(self, f):
    r = restore(self, f)
    print("from", len(r))
    return r
def saved(self, *a):
    save(self, *a)
    saves.append(1)
    if kill and len(saves) == 2:
        os.kill(os.getpid(), signal.SIGKILL)
Trainer.save, Trainer.restore = saved, restored
kp._train("bvdp-rect-0.03", *kp._setting(config, "bvdp-rect-0.03"), seeds, True)
"""
    config = {**TOY, "ppo": {**TOY["ppo"], "total_steps": 1280}}      # 10 updates; an episode ends in most

    def go(folder, kill):
        return subprocess.run([sys.executable, "-c", script, json.dumps([config, seeds, kill])], cwd=kp.ROOT,
                              env={**os.environ, "KRYLOV2019_CACHE": str(folder), "JAX_PLATFORMS": "cpu"},
                              capture_output=True, text=True)

    assert go(tmp_path / "a", True).returncode == -signal.SIGKILL
    assert [f.suffix for f in (tmp_path / "a").iterdir()] == [".part"]
    again = go(tmp_path / "a", False)
    assert again.returncode == 0 and "from 4" in again.stdout, again.stderr
    assert go(tmp_path / "b", False).returncode == 0
    a, b = (sorted((tmp_path / k).iterdir()) for k in "ab")
    assert [f.name for f in a] == [f.name for f in b] and len(a) == len(seeds)
    for f, g in zip(a, b):
        x, y = np.load(f), np.load(g)
        assert len(x["reward"]) == 10
        for k in y.files:
            np.testing.assert_array_equal(x[k], y[k])
