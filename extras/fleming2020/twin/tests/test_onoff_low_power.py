# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""studies/onoff_low_power.py: the new bursts, the controller, the matched rivals, the choice, stop-and-go-on, the score."""
import json
import os
import sys
import types

import numpy as np
import pytest

TWIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [TWIN, os.path.join(TWIN, "studies")]
import onoff_low_power as o
from fleming_twin import network
from onoff_low_power import bw, low, pt

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(network.UPSTREAM, "burst_times_1.txt")),
                                reason="upstream not fetched")
PICK = dict(rule=o.rule("single", 0.65), blind=[1.5, 20])
N = o.SCORED["calls"]


def test_the_seeds_are_new_and_apart():
    tune, scored = set(o.TUNE["seeds"]), set(o.SCORED["seeds"])
    assert not tune & scored and min(tune | scored) >= 500      # 0-131, 210-, 400-499 and 900- were used before


def test_new_signals_are_made_like_the_shipped_ones_and_all_differ():
    short, long, seen = [], [], set()
    for s in o.SCORED["seeds"]:
        t, high = o.new_signal(s)
        d = np.diff(t)
        assert t[0] == 6100.0 and np.all(d[1::2] == 300.0) and high[0] and not high[1]
        burst = d[::2]
        assert np.all((burst == 100.0) | ((burst >= 600.0) & (burst <= 1000.0)))
        short.append((burst == 100.0).mean())
        long += list(burst[burst > 100.0])
        seen.add(burst[:20].tobytes())
        tt, v = o.new_drive(s, 28020.0)
        assert set(np.round(v, 6)) == {0.245, 0.225} and v[0] == v[1] == 0.245 and np.all(np.diff(tt) > 0)
    assert len(seen) == 40 and abs(np.mean(short) - 0.49) < 0.03 and abs(np.mean(long) - 800) < 15
    share = [o.high_at(s, o.call_ms(N)).mean() for s in o.SCORED["seeds"]]
    assert abs(np.mean(share) - 0.598) < 0.03                    # the shipped ten over the same 20 s


def test_the_reader_uses_the_past_only_and_reads_beta():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 4000))
    y = x.copy()
    y[:, 2000:] += 5.0
    a, b = o.Reader(2), o.Reader(2)
    ra = np.stack([a.push(x[:, k:k + 40]) for k in range(0, 4000, 40)])
    rb = np.stack([b.push(y[:, k:k + 40]) for k in range(0, 4000, 40)])
    assert np.array_equal(ra[:50], rb[:50]) and not np.allclose(ra[50:], rb[50:])
    t = np.arange(8000) / 2000.0
    level = {f: o.Reader(1).push(np.sin(2 * np.pi * f * t)[None])[0] for f in (25, 10, 130)}
    assert abs(level[25] - 2 / np.pi) < 0.03 and level[10] < 0.3 * level[25] and level[130] < 0.08 * level[25]


def test_the_switch():
    sw = o.switch_for([dict(on=1.0, ratio=0.5, min_on=3, min_off=2)])
    u = o.UNIT_MV
    got = [sw.step(np.array([r * u]))[0] for r in (0.9, 1.1, 0.1, 0.1, 0.1, 9.0, 9.0, 0.7, 0.7, 0.7, 0.4, 0.4)]
    # on at call 1; may leave at call 4 at the earliest; back on at call 6 at the earliest; 0.7 lies in the hold band
    assert np.allclose(np.round(np.array(got) / pt.STEP_MA), [0, 1, 2, 3, 2, 1, 2, 3, 4, 5, 4, 3])
    sw = o.switch_for([o.rule("single", 0.5)])
    assert max(sw.step(np.array([1.0]))[0] for _ in range(20)) == 1.5


def test_the_controller_acts_one_call_after_its_reading():
    copies, policy = o.assemble(o.first_rows(PICK)[:3], N)
    rec = dict(reading=np.zeros((3, N)))
    policy.observe(np.zeros((3, 4039)))
    lfp = np.full((3, 40), 0.0)
    out = policy.act(0, copies[1][:, 0], rec)
    assert out[1] == 0 and np.isfinite(out).all()
    policy.observe(lfp)
    policy.reader.tail[:] = 1.0
    policy.observe(lfp)                                          # a high reading now ...
    assert policy.act(1, copies[1][:, 1], rec)[1] == 0          # ... acts one call later
    policy.observe(lfp)
    assert policy.act(2, copies[1][:, 2], rec)[1] == pytest.approx(pt.STEP_MA)


def test_rivals_have_the_controllers_power():
    played = {s: pt.ramped(pt.runs(o.high_at(s, o.call_ms(N))), 1.5, N) for s in o.SCORED["seeds"]}    # 14 to 23 % power
    for cand in o.BLIND[1:2]:
        rows = o.second_rows(dict(PICK, blind=list(cand)), played)
        assert len(rows) == 120
        for c, s, x in rows:
            if c != "replay":
                assert abs(o.power(x) / o.power(played[s]) - 1) < 1e-6
            else:
                assert np.array_equal(x, played[o.next_seed(s)])
            assert c != "blind" or abs(x.max() - 1.5) < 0.01     # the controller's own peak
            assert c == "constant" or np.abs(np.diff(x)).max() <= pt.STEP_MA + 1e-9
    assert sorted(o.next_seed(s) for s in played) == sorted(played) and all(o.next_seed(s) != s for s in played)


def test_blind_rhythms_are_blind_and_periodic():
    for cand in o.BLIND:
        x, peak = o.rhythm(cand, 500, o.TARGET_MA2, 600)
        assert abs(peak - cand[0]) < 0.004 and x.max() == pytest.approx(peak)
        ups = np.flatnonzero((np.diff(x) > 1e-9) & (np.diff(x, prepend=9)[:-1] <= 1e-9))[2:-1]    # each ramp's start
        assert set(np.diff(ups)) == {cand[1]}
        assert abs(o.power(x) / o.TARGET_MA2 - 1) < 1e-6


def test_at_target():
    assert o.at_target((0.5, 1.0), (2.4, 0.0), (40.0, 20.0)) == (pytest.approx(0.5 ** 0.5), pytest.approx(30.0))
    assert o.at_target((0.5, 1.0), (1.0, 0.5), (40.0, 20.0)) is None
    assert o.at_target((0.5, 1.0), (3.0, 2.0), (40.0, 20.0)) is None


def made_up(rows, gain):
    """A run in which beta follows the drive and falls with the amplitude; ``gain``: {condition: extra suppression}."""
    got = {}
    for c, s, x in rows:
        n = o.TUNE["calls"] if s in o.TUNE["seeds"] else N
        high = o.high_at(s, o.call_ms(n))
        if isinstance(x, dict):
            lo, *_, hi = o.FAMILIES[x["family"]]["on"]             # the higher the threshold, the less time on
            x = low.ramped_rows((np.arange(n)[None] + s) % 60 < 48 - 32 * (x["on"] - lo) / (hi - lo), np.array([1.5]))[0]
        beta = np.where(high, 0.25, 0.1) * (1 - gain.get(c, 0.2) - 0.001 * (s % 7))
        got[c, s] = dict(amp=np.array(x), beta_end=beta, reading=np.zeros(n))
    return got


def test_the_choice_compares_families_at_the_target_power():
    gain = {"off": 0.0, "blind@1.5mA/0.4s": 0.31, **{"band@%g" % x: 0.35 for x in o.FAMILIES["band"]["on"]}}
    p = o.choose(made_up(o.tune_rows(), gain))
    assert p["rule"]["family"] == "band" and p["blind"] == [1.5, 20]
    assert o.FAMILIES["band"]["on"][0] < p["rule"]["on"] < o.FAMILIES["band"]["on"][-1]


def test_score_reads_a_made_up_run():
    one = o.first_rows(PICK)
    got = made_up(one, {"off": 0.0, "onoff": 0.35, "on_time": 0.39})
    two = o.second_rows(PICK, {s: got["onoff", s]["amp"] for s in o.SCORED["seeds"]})
    got.update(made_up(two, {"constant": 0.15, "blind": 0.29, "replay": 0.28}))
    r = o.score(got)
    assert r["verdict"] == "win" and r["following_beta"] == "better" and r["contrasts"]["onoff-blind"]["whole"]["n"] == 40
    assert r["contrasts"]["onoff-blind"]["whole"]["mean"] == pytest.approx(6.0, abs=0.1)
    assert max(r["largest_power_gap_pct"].values()) < 1e-3
    for s in o.SCORED["seeds"]:
        got["blind", s] = got["onoff", s]
    assert (o.score(got)["verdict"], o.score(got)["lost_to"]) == ("loss", ["blind"])


class FakeLoop:
    """A circuit whose LFP is a 25 Hz wave that shrinks with the last amplitude."""
    def __init__(self, copies):
        self.k, self.amp, self.copies = 0, np.zeros(copies), copies

    def lfp(self, a, b):
        t = np.arange(a, b) / 2000.0
        slow = 1 + 0.8 * np.sin(2 * np.pi * 1.3 * t[None] + np.arange(self.copies)[:, None])
        return 4e-4 * slow * np.sin(2 * np.pi * 25 * t) * (1 - self.amp[:, None] / 2)

    def start(self):
        return dict(lfp=self.lfp(-4039, 0))

    def step(self, amp):
        self.amp, k = np.array(amp), self.k
        self.k += 1
        return dict(lfp=self.lfp(40 * k, 40 * k + 40), amplitude=self.amp, beta=self.amp * 0 + 1.0)


def test_a_stopped_run_goes_on_as_if_unbroken():
    rows = [r for r in o.tune_rows() if r[1] == 500]

    def play(stop_at=None):
        (labels, plan, _), policy = o.assemble(rows, 600)
        loop, rec = FakeLoop(len(rows)), {m: np.zeros(plan.shape) for m in pt.REC + policy.RECORDS}
        policy.observe(loop.start()["lfp"])
        if stop_at is not None:
            assert not pt.advance(loop, plan, rec, 0, lambda k: "leave" if k == stop_at else None, lambda k: None, policy)
            kept = {m: np.array(v) for m, v in policy.state().items()}
            _, policy = o.assemble(rows, 600)
            policy.restore(kept)
            assert pt.advance(loop, plan, rec, stop_at + 1, lambda k: None, lambda k: None, policy)
        else:
            assert pt.advance(loop, plan, rec, 0, lambda k: None, lambda k: None, policy)
        return rec, policy
    (a, pa), (b, pb) = play(), play(237)
    assert all(np.array_equal(a[m], b[m]) for m in a) and np.array_equal(pa.lead, pb.lead)
    ruled = [i for i, r in enumerate(rows) if isinstance(r[2], dict)]
    assert all(0 < (a["amp"][i] > 0).mean() < 1 for i in ruled)
    sw = o.switch_for([rows[i][2] for i in ruled])               # what ``load`` checks
    assert np.array_equal(np.stack([sw.step(a["reading"][ruled, k]) for k in range(600)], axis=1), a["amp"][ruled])


def test_the_cost_check_and_the_pick_file(tmp_path):
    assert o.cost_s(3.7) < o.LIMIT_S < o.cost_s(5.0) and len(o.tune_rows()) == 190
    a = types.SimpleNamespace(out=str(tmp_path))
    os.makedirs(tmp_path / "tune")
    (tmp_path / "tune" / "table.npz").write_bytes(b"x")
    (tmp_path / "pick.json").write_text(json.dumps(dict(PICK, tune_sha256="other")))
    with pytest.raises(SystemExit, match="doesn't belong"):
        o.pick_of(a)
    assert bw.HIGH_NA == 0.245
