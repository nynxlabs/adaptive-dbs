# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The slow-beta study's drive on the twin's own clock."""
from __future__ import annotations

import os
import sys

import numpy as np

TWIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(TWIN)))
sys.path[:0] = [TWIN, os.path.join(TWIN, "studies"), ROOT]
import clinical_slow as study  # noqa: E402

from adapters.scenarios import clinical_slow as cs  # noqa: E402


def test_the_drive_changes_on_the_second_and_a_reading_is_marked_150_ms_before_it():
    seeds = study.SCORED["seeds"]
    drive, high = study.drives(cs, seeds, 90.0), study.drive_high(cs, seeds, 90.0)
    t, v = drive[640]
    assert t.tolist() == [0, 18020, 48020, 78020] and v.tolist() == [0.225, 0.245, 0.225, 0.245]
    for s in seeds[:4]:
        t, v = drive[s]
        for k in (0, 499, 506, 507, 508, 1256, 1257, 1258, 4499):
            at = 8020 + 20 * (k + 1) - 150
            assert high[s][k] == (v[np.flatnonzero(t <= at + 1e-6)[-1]] == 0.245), (s, k)


def test_the_smoke_run_changes_the_drive_inside_the_run():
    for t, v in study.smoke_drives([920, 921], 20.0).values():
        assert t.tolist() == [0, 2640] and set(v) == {0.225, 0.245}
