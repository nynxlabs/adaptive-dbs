# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The fixed patterns of studies/predictive_timing.py: their timing, their power, the stop rule and the loop."""
import os
import sys
import types

import numpy as np
import pytest

TWIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [TWIN, os.path.join(TWIN, "studies")]
import biswas2024 as bw  # noqa: E402
import clinical_bursts as sig  # noqa: E402
import predictive_timing as pt  # noqa: E402
from fleming_twin import batch, dbs, network  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(network.UPSTREAM, "burst_times_1.txt")),
                                reason="upstream not fetched")
N, SEEDS = 1500, range(440, 450)


@pytest.fixture(scope="module")
def pats():
    return {s: pt.patterns(s, N) for s in SEEDS}


class Recorder(batch.ClosedLoop):
    """The real loop's DBS waveform, without a network behind it."""
    def __init__(self, n_copies):
        self.twin = tw = types.SimpleNamespace(B=n_copies, n=0, run=self.keep)
        self.train, self.prev, self.k, self._j_from = dbs.PulseTrain(bw.SS_MS), None, 0, 0
        self.amp_max_mA = batch.AMP_MAX_MA
        self.history, self.wave = dict(amplitude=[]), []
        tw.n = self.train.call_step(0)

    def keep(self, L, unit, sel, A, NE):
        self.wave.append((unit[:, None] * A[:, sel].T)[:-1])   # the last sample opens the next call's stretch
        self.twin.n += L

    def _obs(self, _):
        return {}


@pytest.fixture(scope="module")
def played(pats):
    """{(label, seed): mA per 0.01 ms step} as the plant gets it, for two seeds."""
    labels = [(c, s) for s in (440, 445) for c in pt.LABELS[1:]]
    loop = Recorder(len(labels))
    for k in range(N):
        loop.step(np.array([pats[s][0][c][k] for c, s in labels]))
    return dict(zip(labels, np.concatenate(loop.wave).T, strict=True))


def test_ten_seeds_play_the_ten_signals(pats):
    assert sorted(f["signal"] for _, f in pats.values()) == list(range(1, 11))


def test_shifts_are_exactly_200_ms(pats, played):
    for p, _ in pats.values():
        for peak in pt.PEAKS_MA:
            on, late, early = (p["%s@%g" % (t, peak)] for t in ("on_time", "late", "early"))
            assert np.array_equal(late[10:], on[:-10]) and np.array_equal(early[:-10], on[10:])
            assert not late[:10].any() and not early[-10:].any()
    for s in (440, 445):   # in the waveform itself: 20,000 steps, to within the pulse clock's own 0.12 ms
        for peak in pt.PEAKS_MA:
            starts = {}
            for t in ("on_time", "late", "early"):
                x = played["%s@%g" % (t, peak), s]
                at = np.flatnonzero((x > 0) & (np.concatenate([[0.0], x[:-1]]) == 0))
                starts[t] = np.stack([at, x[at]])
            on = starts["on_time"]
            for t, by in (("late", 20000), ("early", -20000)):
                got = starts[t]
                assert abs(got.shape[1] - on.shape[1]) <= 12 and on.shape[1] > 2000
                near = got[0][np.clip(np.searchsorted(got[0], on[0] + by - 300), 0, got.shape[1] - 1)]
                assert np.mean(np.abs(near - on[0] - by) <= 12) > 0.98


def test_on_time_starts_and_stops_with_the_drive(pats):
    """The amplitude first rises (falls) at the first call after the drive goes up (down)."""
    for s, (p, _) in pats.items():
        t, v = sig.burst_schedule(sig.burst_signal(s), bw.HIGH_NA, pt.end_ms(N))
        up, down = t[1:][np.diff(v) > 0], t[1:][np.diff(v) < 0]
        d = np.diff(np.concatenate([[0.0], p["on_time@2.5"], [0.0]]))
        rises = np.flatnonzero((d[:-1] > 0) & (np.concatenate([[0.0], d[:-2]]) <= 0))
        falls = np.flatnonzero((d[:-1] < 0) & (np.concatenate([[0.0], d[:-2]]) >= 0))
        assert len(rises) == len(falls) == pats[s][1]["stimulated"]
        for ks, switches in ((rises, up), (falls, down)):
            ms = bw.SS_MS + 2020.0 + 20.0 * ks
            lag = ms - switches[np.searchsorted(switches, ms + 1e-6, side="right") - 1]
            assert lag.min() >= -1e-6 and lag.max() < 20.0


def test_ramps_peaks_and_nothing_cut_off(pats):
    for p, f in pats.values():
        assert f["stimulated"] >= f["bursts"] - 3
        k0, k1 = f["window"]
        assert f["high_calls_left_out"] <= 8 and k1 - k0 > 1350 and k1 + pt.READ_LAG_CALLS <= N
        for amp in p.values():
            assert not amp[:k0].any() and not amp[k1:].any()
        for c, amp in p.items():
            if c != "off" and not c.startswith("constant"):
                assert np.abs(np.diff(amp)).max() <= 0.24 + 1e-12
                assert amp.max() == float(c.split("@")[1]) and amp[0] <= 0.24 and amp[-1] == 0.0


def test_same_power_in_the_waveform_the_plant_plays(pats, played):
    for s in (440, 445):
        for peak in pt.PEAKS_MA:
            got = np.array([np.sum(played["%s@%g" % (t, peak), s] ** 2) for t in pt.TIMINGS])
            assert np.abs(got / got[0] - 1).max() < 0.002, got
            assert abs(got[-1] / got[0] - 1) < 1e-3, got     # the matched constant
    for _, f in pats.values():
        for peak in pt.PEAKS_MA:
            got = np.array([f["power_mA2"]["%s@%g" % (t, peak)] for t in pt.TIMINGS])
            assert np.abs(got / got[0] - 1).max() < 0.002 and abs(got[-1] / got[0] - 1) < 1e-9


def test_reordered_keeps_the_bursts_and_loses_the_timing(pats):
    for s, (p, f) in pats.items():
        a, b = p["on_time@2.5"], p["reordered@2.5"]
        assert np.array_equal(np.sort(a), np.sort(b)) and not np.array_equal(a, b)
        assert f["reordered_correlation"] < 0.05
        high = pt.drive_high(sig.burst_signal(s), N)
        assert np.corrcoef(a, high)[0, 1] > 0.5 and abs(np.corrcoef(b, high)[0, 1]) < 0.12


def test_a_shift_never_drops_stimulation():
    with pytest.raises(ValueError):
        pt.shifted(np.array([0.0, 0.0, 1.0]), 1)
    with pytest.raises(ValueError):
        pt.shifted(np.array([1.0, 0.0, 0.0]), -1)


@pytest.mark.parametrize("late, const, want", [
    ((5.0, 1.0, 9.0), (2.0, 0.5, 3.5), "go on"),
    ((3.0, 0.1, 5.9), (2.0, 0.5, 3.5), "go on"),
    ((2.9, 1.0, 4.8), (2.0, 0.5, 3.5), "unclear"),      # clearly better, but by less than 3
    ((5.0, -1.0, 11.0), (2.0, 0.5, 3.5), "unclear"),
    ((5.0, 1.0, 9.0), (0.5, -1.0, 2.0), "unclear"),
    ((1.0, -0.9, 2.9), (2.0, 0.5, 3.5), "stop"),        # can't be 3 points better than late
    ((5.0, 1.0, 9.0), (-2.0, -3.5, -0.5), "stop"),      # can't beat the constant
])
def test_stop_rule(late, const, want):
    d = lambda x: dict(mean=x[0], ci95=[x[1], x[2]])
    got, why = pt.verdict(d(late), d(const))
    assert got == want and bool(why) == (want == "stop")


def test_interval_is_a_t_interval():
    r = pt.interval([1.0, 2.0, 3.0, 4.0])
    assert r["mean"] == 2.5 and np.allclose(r["ci95"], [2.5 - 3.18245 * r["sd"] / 2, 2.5 + 3.18245 * r["sd"] / 2], atol=1e-4)


def test_score_reads_a_made_up_run(pats):
    """Beta that falls with the amplitude of the moment, and more when the drive is high: on time must win."""
    got = {}
    for s, (p, _) in pats.items():
        high = pt.drive_high(sig.burst_signal(s), N)
        for c, amp in p.items():
            got[c, s] = dict(amp=amp, beta_end=np.where(high, 0.25 * (1 - amp / 4), 0.08))
    r = pt.score(got, list(SEEDS))
    assert r["verdict"] == "go on" and r["contrasts"]["on_time-late@2.5"]["whole"]["mean"] > 3
    s = 440
    k = slice(*(x + 6 for x in pats[s][1]["window"]))
    want = 100 * (1 - got["on_time@2.5", s]["beta_end"][k].mean() / got["off", s]["beta_end"][k].mean())
    assert np.isclose(r["per_seed_suppression"]["on_time@2.5"][0], want)
    assert np.isclose(r["power_pct"]["constant@2.5"]["mean"], r["power_pct"]["on_time@2.5"]["mean"])
    for s in SEEDS:
        got["late@2.5", s] = got["on_time@2.5", s]
    assert pt.score(got, list(SEEDS))["verdict"] == "stop"


def test_nothing_outside_the_window_counts(pats):
    """A constant that only matches over the window, and beta that differs only outside it: no difference."""
    got = {}
    for s, (p, f) in pats.items():
        k0, k1 = (x + 6 for x in f["window"])
        for i, (c, amp) in enumerate(p.items()):
            beta = np.full(N, 0.1 * (1 + i))
            beta[k0:k1] = 0.2
            got[c, s] = dict(amp=amp, beta_end=beta)
    r = pt.score(got, list(SEEDS))
    assert all(abs(v["whole"]["mean"]) < 1e-9 for v in r["contrasts"].values())


class FakeLoop:
    """Beta that remembers every amplitude so far."""
    def __init__(self, x=0.0):
        self.x = x

    def step(self, amps):
        self.x = 0.9 * self.x + amps
        return dict(amplitude=amps.copy(), beta=1.0 + self.x)


def test_leaving_and_going_on_equals_one_go():
    plan = np.random.default_rng(0).random((3, 12))
    new = lambda: {m: np.zeros((3, 12)) for m in pt.REC}
    whole, cut, kept = new(), new(), []
    assert pt.advance(FakeLoop(), plan, whole, 0, lambda k: None, None)
    loop = FakeLoop()
    assert not pt.advance(loop, plan, cut, 0, lambda k: "leave" if k == 6 else None, kept.append)
    assert kept == [6] and not cut["beta_end"][:, 7:].any()
    assert pt.advance(FakeLoop(loop.x), plan, cut, kept[0] + 1, lambda k: "save" if k == 8 else None, kept.append)
    assert kept == [6, 8] and all(np.array_equal(whole[m], cut[m]) for m in pt.REC)
