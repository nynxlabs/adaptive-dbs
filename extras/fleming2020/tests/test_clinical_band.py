# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Reading the finished studies over other beta bands, on made-up LFPs with known answers."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
STUDIES = Path(__file__).resolve().parents[1] / "twin/studies"


@pytest.fixture
def band(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("clinical_band_study", STUDIES / "clinical_band.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_beta_that_moves_out_of_the_narrow_band_is_still_seen_in_the_wide_one(band):
    """The drive moves beta from 26 to 17 Hz without changing its size. A rule that only lowers the 26 Hz part wins over
    an even constant on 21-29 Hz and loses on 13-35 Hz."""
    t = np.arange(-4040, 40000) / 2000
    up = {s: (t[4040:] // 5).astype(int) % 2 == s % 2 for s in (0, 1)}
    left = {"off": (1.0, 1.0), "little": (0.5, 1.0), "constant_little": (0.6, 0.6)}      # size left: drive up, drive down
    recs = {}
    for s, u in up.items():
        whole = np.r_[np.full(4040, u[0]), u]
        for c, (a, b) in left.items():
            x = np.where(whole, a * np.sin(2 * np.pi * 26 * t), b * np.sin(2 * np.pi * 17 * t))
            recs[c, s] = {"pre_lfp": x[:4040], "lfp": x[4040:]}
    res = band.read_again(recs, up, (5.0, 20.0), ("little",), ("constant",), lambda x: {"mean": np.mean(list(x.values()))},
                          ((13, 35), (21, 29)))
    wide, narrow = res["13-35"], res["21-29"]
    assert wide["off_high_over_low"]["mean"] == pytest.approx(1, abs=0.03) and narrow["off_high_over_low"]["mean"] > 5
    assert wide["little minus constant"]["whole"]["mean"] == pytest.approx(-15, abs=1)       # 25 against 40
    assert wide["little minus constant"]["high"]["mean"] == pytest.approx(10, abs=1)         # 50 against 40
    assert narrow["little minus constant"]["whole"]["mean"] > 5
