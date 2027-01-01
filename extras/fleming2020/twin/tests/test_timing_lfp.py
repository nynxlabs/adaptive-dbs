# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Keeping the LFP of the low-power timing run: written whole, also over a stop, and refused at the first difference."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

TWIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [TWIN, os.path.join(TWIN, "studies")]
import timing_lfp as t  # noqa: E402
from fleming_twin import network  # noqa: E402

B, N = 3, 12


X = np.random.default_rng(5).normal(size=(B, 4039 + 40 * N)) + np.sin(2 * np.pi * 25 / 2000 * np.arange(4039 + 40 * N))
BETA = t.readings(X[:, :4039].astype(np.float32), X[:, 4039:].astype(np.float32))


class Loop:
    """A loop that plays the signal X and the readings the script makes of it."""

    def __init__(self, k=-1):
        self.k = k

    def _lfp(self, a, b):
        return X[:, 4039 + a:4039 + b]

    def start(self):
        self.k = 0
        return {"lfp": self._lfp(-4039, 0)}

    def step(self, amp):
        k, self.k = self.k, self.k + 1
        return {"lfp": self._lfp(40 * k, 40 * (k + 1)), "beta": BETA[:, k], "amplitude": np.asarray(amp, float)}


@pytest.fixture
def want():
    amp = np.random.default_rng(0).random((B, N))
    return dict(labels=np.array(["off/1", "on_time/1", "blind/1"]), planned=amp, amp=amp, beta_end=BETA.copy())


def files(folder, want, **over):
    np.savez(folder / "table.npz", **{**want, **over})
    (folder / "table.json").write_text(json.dumps(dict(twin_dirty=False, code_changed_during_run=False, wall_s=3600.0, call_s_median=2.7,
                                                       resumed_after_calls=[], twin_commit="abc")))


def test_the_whole_lfp_is_kept_over_a_stop(tmp_path, want):
    first, out = tmp_path / "first", tmp_path / "out"
    first.mkdir()
    files(first, want)
    cls = t.recording(Loop, str(out), want)
    loop = cls()
    loop.start()
    for k in range(8):                    # stopped after call 7, the last checkpoint after call 4
        loop.step(want["amp"][:, k])
    files(out, want)
    assert not t.verify(first, out)["ok"]        # calls 8 to 11 aren't written
    loop = cls(k=5)
    for k in range(5, N):
        loop.step(want["amp"][:, k])
    assert np.allclose(np.load(out / "lfp.npy"), Loop()._lfp(0, 40 * N), atol=1e-6)
    assert np.load(out / "pre_lfp.npy").shape == (B, 4039)
    res = t.verify(first, out)
    assert res["ok"] and res["readings_compared"] == B * N
    files(out, want, beta_end=np.nextafter(want["beta_end"], 9))
    assert not t.verify(first, out)["ok"]
    files(out, want)
    lfp = np.load(out / "lfp.npy")
    np.save(out / "lfp.npy", np.roll(lfp, 40, axis=1))         # complete, but one call late
    res = t.verify(first, out)
    assert res["lfp_complete"] and all(res["same"].values()) and not res["ok"]


@pytest.mark.parametrize("what", ["beta_end", "amp"])
def test_the_first_difference_stops_the_run(tmp_path, want, what):
    want = {**want, what: want[what].copy()}
    want[what][2, 1] = np.nextafter(want[what][2, 1], 9)
    loop = t.recording(Loop, str(tmp_path / "out"), want)()
    loop.start()
    amp = np.random.default_rng(0).random((B, N))
    loop.step(amp[:, 0])
    with pytest.raises(SystemExit, match="call 1 isn't the first run's"):
        loop.step(amp[:, 1])


def test_too_slow_a_run_stops(tmp_path, want, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(t, "TIMED_CALLS", 5)
    monkeypatch.setattr(t.low, "SETUP_CALLS", 1988)
    monkeypatch.setattr(t.time, "time", lambda: now.__setitem__(0, now[0] + 6.0) or now[0])
    loop = t.recording(Loop, str(tmp_path / "out"), want)()
    loop.start()
    with pytest.raises(SystemExit, match="over 3 GPU-hours"):
        for k in range(N):
            loop.step(want["amp"][:, k])


@pytest.mark.skipif(not os.path.exists(os.path.join(network.UPSTREAM, "burst_times_1.txt")), reason="the linked model's files aren't fetched")
def test_the_plan_is_the_first_runs():
    copies = t.low.final_copies(t.PICK)
    labels, plan, facts = copies
    assert plan.shape == (100, 1500) and {f["blind"] for f in facts.values()} == {"blind@1.5mA/0.6s"}
    want = dict(labels=np.array(["%s/%d" % c for c in labels]), planned=plan)
    assert t.same_plan(copies, want)
    assert not t.same_plan(copies, dict(want, planned=plan + 1e-16 + (plan > 0) * 1e-12))


@pytest.mark.skipif(not os.path.exists(os.path.join(network.UPSTREAM, "burst_times_1.txt")), reason="upstream not fetched")
def test_the_band_score_finds_a_lead_where_it_is(tmp_path):
    """Made-up LFPs: on-time halves a 25 Hz rhythm and leaves an 18 Hz one alone, so its lead is smaller over 13-35 Hz."""
    calls, labels = 300, [(c, s) for c in t.low.CONDITIONS for s in (450, 451)]
    x = np.arange(4039 + 40 * calls) / 2000
    size = {"off": 1.0, "on_time": 0.5, "late": 0.8, "constant": 0.9, "blind": 0.8}
    lfp = np.stack([size[c] * np.sin(2 * np.pi * 25 * x) + np.sin(2 * np.pi * 18 * x) for c, _ in labels]).astype(np.float32)
    np.save(tmp_path / "pre_lfp.npy", lfp[:, :4039])
    np.save(tmp_path / "lfp.npy", lfp[:, 4039:])
    np.savez(tmp_path / "table.npz", labels=np.array(["%s/%d" % c for c in labels]))
    (tmp_path / "table.json").write_text(json.dumps({"patterns": {str(s): {"signal": s % 10 + 1, "window": [20, 280]} for s in (450, 451)}}))
    r = t.score(tmp_path, tmp_path)
    narrow, wide = (r["contrasts"]["on_time-blind"][b]["whole"]["mean"] for b in ("21-29", "13-35"))
    assert narrow > wide > 3 and r["contrasts"]["on_time-blind"]["13-35"]["whole"]["n"] == 2


@pytest.mark.parametrize("constant, blind, want", [
    ((12.0, 9.0, 15.0), (5.0, 3.0, 7.0), "holds"),
    ((12.0, 9.0, 15.0), (2.2, 0.9, 3.6), "unclear"),
    ((12.0, 9.0, 15.0), (1.0, 0.0, 2.0), "doesn't hold"),
])
def test_word(constant, blind, want):
    assert t.word(*(dict(mean=m, ci95=[a, b]) for m, a, b in (constant, blind))) == want
