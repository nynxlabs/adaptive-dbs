"""The Grado closed loop on the JAX backend (adapters/grado2018_jax.py) against adapters/grado2018.py,
on the CPU in float64: same noise, same pulses, same trace. Wiring checks on short runs;
the longer parity runs are pre-registered in plants/parkinsons/vanalbada2009/PARITY.md."""
import importlib.util
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # tests never touch the GPU
if importlib.util.find_spec("jax") is None:
    pytest.skip("jax not installed (uv sync --group gpu)", allow_module_level=True)

from adapters import grado2018 as ref  # noqa: E402
from adapters import grado2018_jax as jx  # noqa: E402

# the scale and bounds of our first scored runs
CFG = ref.ADCConfig(mv_per_ma=0.042,
                    bounds={"phase": (0.0, 2 * np.pi), "threshold_db": (-60.0, -25.0), "amplitude_ma": (0.0, 5.0)})
# phase (rad), threshold (dB), amplitude (mA): always firing, thresholded, off, wrapped phase, large amplitude
POINTS = np.array([[2.06, -60.0, 2.4], [2.06, -40.0, 2.4], [1.0, np.inf, 2.0], [5.5, -45.0, 4.0], [4.0, -60.0, 5.0]])


def test_same_noise_same_pulses_and_trace():
    """Beside make(): every lane gets the same number of pulses, and the GPi trace agrees at every step."""
    n = 2500
    plant, stim = ref.make(CFG, len(POINTS), np.random.default_rng(4))
    loop = jx.ClosedLoop(CFG, len(POINTS), rng=np.random.default_rng(4), platform="cpu")
    loop.set(POINTS)
    x = loop.run(n, record=("p1",))["p1"]
    want = np.empty_like(x)
    for k in range(n):
        dv, _ = stim.step(plant.lfp(), *POINTS.T)
        plant.step(dv)
        want[k] = plant.lfp()
    np.testing.assert_array_equal(loop.pulses, stim.pulses)
    assert (stim.pulses[[0, 1, 3, 4]] > 5).all() and stim.pulses[2] == 0 and stim.pulses[1] < stim.pulses[0]
    np.testing.assert_allclose(x, want, rtol=0, atol=1e-9)


def test_lane_seeds_dont_depend_on_the_batch():
    a = jx.lane_seeds((3,), 1000)
    assert len(set(a)) == 1000
    np.testing.assert_array_equal(jx.lane_seeds((3,), 10, start=5), a[5:15])


@pytest.mark.slow
@pytest.mark.parametrize("part", ["same-noise", "stats", "speed"])
def test_parity_script_smoke(part):
    """The pre-registered runs' script works end to end. Three lanes on used-up seeds: its verdicts mean nothing."""
    import json
    import subprocess
    import sys

    from plants.light_parity import ROOT, SMOKE_NOTE
    r = subprocess.run([sys.executable, "-m", "adapters.grado2018_parity", part, "--smoke"], cwd=ROOT,
                       env={**os.environ, "JAX_PLATFORMS": "cpu"}, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    print(r.stdout)
    assert json.loads((ROOT / "runs" / "vanalbada2009_parity" / f"smoke_{part}.json").read_text())["smoke"] == SMOKE_NOTE
