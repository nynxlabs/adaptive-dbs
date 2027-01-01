"""The burst-gated phase-locked controller (West et al. 2022), on signals with a known phase."""
import math

import numpy as np
import pytest

from adapters import west2022_panels as panels
from adapters.interface import Observation, SignalSpec
from adapters.pairing import Adapter
from controllers.parkinsons.west2022 import (
    PHASES_RAD,
    PhaseLocked,
    Playback,
    envelope_threshold,
    sense,
)
from plants.parkinsons.west2022 import WestPlant

SPEC = {"stn_v": SignalSpec("stn_v", "model units", 1000.0)}
TEST = {"R": 0.6, "sigma": 0.01, "h_ms": 0.05}


def _drive(ctrl, x):
    """Feed a 1 kHz record in 25 ms pieces; x[0] is at t = 1 ms."""
    out = []
    for k in range(0, len(x) + 1, 25):
        seg = x[max(k - 25, 0):k]
        out.append(ctrl.act(Observation(k / 1000 - 0.025, k / 1000, {"stn_v": seg}, SPEC)))
    return out


def _angle(a):
    return abs(math.remainder(a, 2 * math.pi))


def test_twelve_bins_hold_the_printed_phases():
    deg = [round(math.degrees(p)) for p in PHASES_RAD]
    assert len(deg) == 12 and {90, 150, 330} <= set(deg)


@pytest.mark.parametrize("offset", [0.0, 1.0, 2.5, 4.0])
def test_phase_is_recovered_on_a_clean_18_hz_sine(offset):
    t = np.arange(-2999, 1) / 1000
    x = 3.0 + 2.0 * np.sin(2 * np.pi * 18 * t + offset)
    env, phase = sense(x, 1000.0)
    # the record's cut-off end bends the filtered signal, so not exact
    assert _angle(phase - offset) < math.radians(25)
    # and 25 ms before the padded end the envelope reads about a third low; half a second back it's exact
    assert 0.6 * 2 < env < 0.75 * 2
    assert sense(x, 1000.0, gate_delay_s=0.5)[0] == pytest.approx(2.0, rel=0.01)


def test_gate_timing():
    t = np.arange(1, 6001) / 1000
    c = PhaseLocked(shift_rad=0.0, amplitude=0.25, threshold=0.1)
    on = np.array([bool(cmd.on) for cmd in _drive(c, np.sin(2 * np.pi * 18 * t))])
    # 3 s to fill the buffer, then 500 ms on, 500 ms off, as the envelope stays high
    assert c.bursts == pytest.approx([3.0, 4.0, 5.0, 6.0])
    assert not on[:120].any() and on[120:140].all() and not on[140:160].any() and on[160:180].all()
    quiet = PhaseLocked(shift_rad=0.0, amplitude=0.25, threshold=5.0)
    assert not any(cmd.on for cmd in _drive(quiet, np.sin(2 * np.pi * 18 * t)))


def test_shift_moves_the_command_phase():
    x = np.sin(2 * np.pi * 18 * np.arange(1, 3501) / 1000)
    a, b = (_drive(PhaseLocked(shift_rad=s, amplitude=0.25, threshold=0.1), x)[-3].phase_rad
            for s in (0.0, math.radians(150)))
    assert _angle(b - a - math.radians(150)) < 1e-9


def test_fixed_phase_ignores_the_signal():
    t = np.arange(1, 3501) / 1000
    runs = [_drive(PhaseLocked(shift_rad=0.0, amplitude=1, threshold=0.1, policy="fixed_phase"),
                   np.sin(2 * np.pi * 18 * t + a)) for a in (0.0, 2.0)]
    assert [c.phase_rad for c in runs[0][120:]] == [c.phase_rad for c in runs[1][120:]]


def test_threshold_is_the_envelope_percentile():
    t = np.arange(20_000) / 1000
    assert envelope_threshold(5 + 2 * np.sin(2 * np.pi * 18 * t), 1000.0) == pytest.approx(2.0, rel=0.02)


def test_closed_loop_on_the_plant_and_playback():
    """Wiring only: made-up R and sigma."""
    c = PhaseLocked(shift_rad=0.0, amplitude=0.25, threshold=0.0, amplitude_units="intrinsic-noise SD")
    a = Adapter(c, WestPlant(TEST, 1)).run(4.0, seed=1)
    assert c.bursts == pytest.approx([3.0])
    b = Adapter(Playback(c.commands, c.needs), WestPlant(TEST, 1)).run(4.0, seed=1)
    assert np.array_equal(a.signal("m2_v"), b.signal("m2_v"))
    sham = PhaseLocked(shift_rad=0.0, amplitude=0.0, threshold=0.0)
    off = Adapter(sham, WestPlant(TEST, 1)).run(4.0, seed=1)
    assert sham.bursts == c.bursts                                  # same gate, marks the same epoch
    assert np.array_equal(a.signal("stn_v")[:3000], off.signal("stn_v")[:3000])
    assert not np.array_equal(a.signal("stn_v")[3000:], off.signal("stn_v")[3000:])


def test_panel_entries_run():
    """Wiring only: every panel entry returns finite features on a short record."""
    cfg = TEST | {"seconds": 12.0, "amplitude": 0.25, "phase_stride": 6, "playback_seed_offset": 1000}
    grid = {"h_ms": 0.05, "seconds": 5.0, "R_grid": [0.6], "sigma_grid": [0.01]}
    phase = {"seconds": 6.0, "bisections": 2, "match_plv": 0.952}
    for fn, config in ((panels.states, cfg), (panels.arc, cfg), (panels.recovery, cfg),
                       (panels.calibrate, grid), (panels.phase, phase)):
        out = fn(config, 0)["features"]
        assert len(out["x"]) == len(out["y"]) and np.isfinite(out["y"]).all(), fn.__name__
