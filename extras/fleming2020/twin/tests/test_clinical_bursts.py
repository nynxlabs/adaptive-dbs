# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The burst study's drive: the shipped signals, when each is up, and the pulses each call holds."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

TWIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [TWIN, os.path.join(TWIN, "studies")]
import clinical_bursts as study  # noqa: E402
from fleming_twin import dbs, network  # noqa: E402

needs_upstream = pytest.mark.skipif(not os.path.exists(os.path.join(network.UPSTREAM, "burst_times_1.txt")),
                                    reason="the linked model's files aren't fetched")


@needs_upstream
def test_the_drive_covers_every_run_and_uses_each_signal_twice():
    seeds = study.SCORED["seeds"]
    assert sorted(study.signal_of(seeds).values()) == sorted(2 * list(range(1, 11)))
    drive = study.drives(seeds, study.SCORED["duration_s"])
    for t, v in drive.values():
        assert t[0] == 0 and t[1] == 6100 and t[-1] > 8020 + 30000 and set(v) == {0.245, 0.225}
    short = study.drives(seeds, 1.2, ss_ms=20.0)            # the same signals, 5.98 s earlier
    assert short[480][0][1] == pytest.approx(120) and np.array_equal(short[480][1], drive[480][1])


@needs_upstream
def test_a_reading_is_marked_by_the_drive_150_ms_before_it():
    high, (t, v) = study.drive_high([480], 30.0)[480], study.drives([480], 30.0)[480]
    assert len(high) == 1500 and 0.5 < high.mean() < 0.7
    for k in (0, 77, 1499):
        at = 8020 + 20 * (k + 1) - 150
        assert high[k] == (v[np.flatnonzero(t <= at)[-1]] == 0.245)


def test_pulse_weights_count_the_scripts_pulses():
    w = study.pulse_weights(1500)
    per_pulse = dbs.PULSE_MS / 0.01
    assert w.sum() == pytest.approx(130 * 30 * per_pulse, rel=0.01) and w.min() > 0


@needs_upstream
def test_the_shipped_signals_follow_the_papers_timing():
    """Ten signals at 0.245 / 0.225 nA, 300 ms gaps, bursts of 100 ms or 600 to 1000 ms (Fleming, Dunn & Lowery 2020;
    the files round times from 10 s on to 1 ms)."""
    for k in range(1, 11):
        t, v = study.burst_schedule(k, 0.245, 38020.0)
        assert t[0] == 0.0 and v[0] == 0.245 and np.allclose(sorted(set(v)), [0.225, 0.245])
        on = np.flatnonzero(v[1:] > 0.24) + 1
        on = on[on + 2 < len(t)]
        burst, gap = t[on + 1] - t[on], t[on + 2] - t[on + 1]
        assert np.allclose(gap, 300.0, atol=1.1)
        assert np.all(np.isclose(burst, 100.0, atol=1.1) | ((burst > 598.9) & (burst < 1001.1)))
