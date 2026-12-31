"""Phase-space and phase-locked pulses: the printed rules, one at a time, then the whole loop on a made-up model."""
import math

import numpy as np
import pytest

from adapters.duchet2021_panels import isostable_stimulation, printed
from adapters.pairing import Adapter
from controllers.essential_tremor.duchet2021.phase_space import CycleTracker, PhaseLockedPulse, PhaseSpaceStim, discount
from controllers.parkinsons.baselines import ContinuousDBS
from plants.essential_tremor.duchet2021 import DuchetPlant
from plants.essential_tremor.duchet2021.toy import TOY

AXIS = np.array([-1.0, 0.0, 1.0])


def test_discount():
    t = np.linspace(0.2, 1.0, 50)
    for b in (-5, 0.1, 5, 10):
        a = discount(t, 0.2, 1.0, b)
        assert (a[0], a[-1]) == pytest.approx((1.0, 0.0)) and np.all(np.diff(a) < 0)
        # Eq. 5 as printed, with a cycle that doesn't start at 0
        n0, now, end = 3.0, 3.4, 5.0
        at = np.linspace(now, end, 9)
        want = (1 / (at - n0) ** b - 1 / (end - n0) ** b) / (1 / (now - n0) ** b - 1 / (end - n0) ** b)
        assert discount(at - n0, now - n0, end - n0, b) == pytest.approx(want)
    assert discount(t, 0.2, 1.0, 0) == pytest.approx(discount(t, 0.2, 1.0, 1e-7), abs=1e-5)
    assert discount(np.array([0.0, 0.5]), 0.0, 1.0, 5).tolist() == [1.0, 0.0]
    assert discount(np.array([0.0, 0.5]), 0.0, 1.0, -5) == pytest.approx([1.0, 1 - 0.5**5])
    with pytest.raises(ValueError):
        discount(t, 1.0, 1.0, 5)


def test_cycle_tracker():
    wave = [-1, 1, 1, -1, -1, 0, 1, -1, 1]
    t = CycleTracker()
    assert [t.update(x) for x in wave] == [False, True, False, False, False, True, False, False, True]
    assert (t.period, t.since) == (3, 0)
    t = CycleTracker(min_steps=4)
    assert [t.update(x) for x in wave][-1] is False and t.period == 4


def make(gamma_now, later, b=-5.0, **kw):
    """Three bins on each axis; the same profile everywhere. Steps of 10 ms, so the 10 Hz limit is 10 steps."""
    gamma = np.broadcast_to(np.array([gamma_now, *later]), (3, 3, 1 + len(later)))
    return PhaseSpaceStim(gamma, AXIS, AXIS, amplitude=0.1, b=b, centre=0.0, dt_s=0.01, **kw)


def run(controller, period=20, cycles=4):
    """Steps (counted from the first full cycle's end) at which a sine makes it stimulate."""
    x = np.sin(2 * np.pi * (np.arange(period * (cycles + 1)) + 0.5) / period - np.pi)
    args = (0.0,) if isinstance(controller, PhaseSpaceStim) else ()
    hits = [k for k, v in enumerate(x) if controller.decide(v, *args)]
    first = period // 2 + period   # crossings fall at period/2, 3 period/2, ...
    return [h - first for h in hits]


def test_stimulates_at_once_if_waiting_brings_nothing():
    assert run(make(-1.0, [0.0] * 20), cycles=3) == [0, 20, 40]


def test_never_where_a_pulse_does_harm():
    assert run(make(0.0, [-1.0] * 20)) == []


def test_waits_for_something_better_until_the_cycle_ends():
    # the same profile at every step promises twice as much one step ahead, all the way
    waits = run(make(-1.0, [-2.0] * 20, b=-5.0), cycles=2)
    eager = run(make(-1.0, [-2.0] * 20, b=10.0), cycles=2)
    assert waits[0] > eager[0] and waits[0] < 20
    # by Eq. 5: it stimulates once 2 alpha(next step) <= 1
    for b, hits in ((-5.0, waits), (10.0, eager)):
        want = next(i for i in range(20) if i == 19 or 2 * discount(i + 1, i, 20, b) < 1)
        assert hits[0] == want


def test_once_per_cycle_and_at_most_10_hz():
    assert run(make(-1.0, [0.0] * 5), period=6, cycles=6)[:3] == [0, 10, 20]   # cycles of 6 steps: the limit decides
    assert run(make(-1.0, [0.0] * 5), period=12, cycles=3) == [0, 12, 24]


def test_bins_are_looked_up_by_position():
    gamma = np.zeros((3, 3, 2))
    gamma[2, 0, 0] = -1.0
    c = PhaseSpaceStim(gamma, AXIS, AXIS, amplitude=0.1, b=5, centre=0.0, dt_s=0.01)
    c.cycle.period, c.cycle.since = 20, 3
    assert not c.decide(0.9, 0.6)
    assert not c.decide(0.4, -0.9)
    assert c.decide(7.0, -7.0)   # off the grid: the closest bin
    with pytest.raises(ValueError):
        PhaseSpaceStim(gamma, AXIS, np.arange(4.0), amplitude=0.1, b=5, centre=0.0, dt_s=0.01)


def test_phase_locked():
    for degrees, step in ((0, 0), (90, 5), (180, 10), (330, 19)):
        c = PhaseLockedPulse(math.radians(degrees), amplitude=0.1, centre=0.0, dt_s=0.01)
        assert run(c, cycles=3) == [s for s in (step, step + 20, step + 40) if s < 50]   # the record ends 50 steps in


def test_phase_locked_late_phase_is_given_at_the_crossing():
    c = PhaseLockedPulse(math.radians(330), amplitude=0.1, centre=0.0, dt_s=0.01)
    c.cycle.update(-1.0)
    c.cycle.period, c.cycle.since = 20, 9        # a 20-step cycle was expected
    assert not c.decide(-0.5)
    assert c.decide(0.5)                         # it ends after 11: stimulate now
    assert c.cycle.period == 11 and not c._done  # and the new cycle still gets its own


def test_loop_on_the_toy_model():
    """Wiring only: a made-up model, 20 s, one seed. Not a result."""
    axis = np.arange(0.38, 0.6201, 0.004)
    dE = 0.01
    phase_space = isostable_stimulation(TOY, axis, axis, amplitude=dE, b=-5, periods=5, dt_s=0.001, control_dt_s=0.001)
    locked = PhaseLockedPulse(math.pi, amplitude=dE, centre=0.5, dt_s=0.001, min_cycle_s=0.05)
    for c in (phase_space, locked):
        plant = DuchetPlant(TOY, 0, max_amplitude=0.1)
        times = Adapter(c, plant).run(20.0, seed=0).pulses().times_s
        assert 40 < len(times) < 160
        if c is phase_space:
            assert np.diff(times).min() > 0.1 - 1e-9
    hf = Adapter(ContinuousDBS(130.0, amplitude=dE), DuchetPlant(TOY, 0, max_amplitude=0.1)).run(1.0, seed=0)
    assert len(hf.pulses()) == 130


def test_printed_panel():
    out = printed({"b": [-5, 0.1, 5, 10], "now": [0.05, 0.3, 0.9], "points": 101}, 0)
    f = dict(zip(out["features"]["x"], out["features"]["y"]))
    assert f["start_error"] < 1e-12 and f["end_error"] < 1e-12 and f["larger_b_discounts_more"] == f["falls_with_time"] == 1.0
    assert f["euler_scale_patient1"] < f["euler_scale_patient5"] < f["euler_scale_patient6"]
