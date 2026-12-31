"""The pre-registered runs' script works end to end: its --smoke mode, on the CPU. Wiring only: three
lanes on used-up seeds, so whatever verdict it prints means nothing (../PARITY.md)."""
import importlib.util
import json
import os
import subprocess
import sys

import pytest

from plants.light_parity import ROOT, SMOKE_NOTE


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="jax not installed (uv sync --group gpu)")
@pytest.mark.parametrize("part", ["same-noise", "stats", "speed"])
def test_smoke(part):
    r = subprocess.run([sys.executable, "-m", "plants.parkinsons.detorakis2015.parity.check", part, "--smoke"], cwd=ROOT,
                       env={**os.environ, "JAX_PLATFORMS": "cpu"}, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    print(r.stdout)
    res = json.loads((ROOT / "runs" / "detorakis2015_parity" / f"smoke_{part}.json").read_text())
    assert res["smoke"] == SMOKE_NOTE
