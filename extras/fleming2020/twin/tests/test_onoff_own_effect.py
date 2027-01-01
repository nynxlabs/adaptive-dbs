# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""studies/onoff_own_effect.py: the estimate, its fit, the controller in the loop, stop-and-go-on, the rivals, the score."""
import argparse
import json
import os
import sys

import numpy as np
import pytest

TWIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [TWIN, os.path.join(TWIN, "studies"), os.path.join(TWIN, "tests")]
import onoff_low_power as o
import onoff_own_effect as e
from fleming_twin import network
from onoff_own_effect import low, pt
from test_onoff_low_power import FakeLoop

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(network.UPSTREAM, "burst_times_1.txt")),
                                reason="upstream not fetched")
PICK = dict(rule=e.rule("wide", 1.2), blind=[1.5, 30])
N = e.SCORED["calls"]


def play(rows, n, stop_at=None):
    """The rows in ``pt``'s loop on a stand-in circuit; stopped after ``stop_at`` and picked up by a new policy."""
    (_, plan, _), policy = e.assemble(rows, n)
    loop, rec = FakeLoop(len(rows)), {m: np.zeros(plan.shape) for m in pt.REC + policy.RECORDS}
    policy.observe(loop.start()["lfp"])
    k0 = 0
    if stop_at is not None:
        assert not pt.advance(loop, plan, rec, 0, lambda k: "leave" if k == stop_at else None, lambda k: None, policy)
        kept, k0 = {m: np.array(v) for m, v in policy.state().items()}, stop_at + 1
        _, policy = e.assemble(rows, n)
        policy.restore(kept)
    assert pt.advance(loop, plan, rec, k0, lambda k: None, lambda k: None, policy)
    return rec, policy


def controllers(seed=560):
    return [r for r in e.tune_rows() if r[1] == seed] + [("old", seed, e.FIRST_RULE)]


def test_seeds_and_bursts_are_new():
    tune, scored = set(e.TUNE["seeds"]), set(e.SCORED["seeds"])
    assert not tune & scored and min(tune | scored) >= 560        # up to 559: spent
    signals = {o.new_signal(s)[0][:40].tobytes() for s in [*o.SCORED["seeds"], *tune, *scored]}
    assert len(signals) == 90
    assert all(o.drive_of(s) is o.new_drive for s in tune | scored) and o.drive_of(505) is pt.shipped_drive
    assert len(e.tune_rows()) == e.WIDTH["tune"] == 200


def test_the_fit_leaves_out_every_run_whose_amplitude_knew_or_followed_the_drive(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    runs = [(c, s, rng.random(200) * 1.5, rng.random(200) * o.UNIT_MV, rng.random(200) < 0.6) for s in (505, 525, 545)
            for c in ("off", "constant", "blind", "replay", "onoff", "on_time", "single@0.35", "blind@1.5mA/0.6s")]
    for f in ("tune", "first", "second"):
        os.makedirs(tmp_path / f)
        (tmp_path / f / "table.npz").write_bytes(b"x")
    monkeypatch.setattr(e, "spent_runs", lambda raw: runs)
    a = e.fit(str(tmp_path))
    assert a["runs"] == 15
    runs[:] = [(c, s, x * (0 if c in ("onoff", "on_time", "single@0.35") else 1), r, h) for c, s, x, r, h in runs]
    assert e.fit(str(tmp_path))["weights"] == a["weights"]


def test_logistic_finds_the_weights():
    rng = np.random.default_rng(1)
    X = np.c_[np.ones(20000), rng.normal(size=(20000, 3)) * (1, 5, 0.2) + (0, 3, 1)]
    w = np.array([-1.0, 0.8, 0.3, -2.0])
    assert np.allclose(e.logistic(X, (rng.random(20000) < 1 / (1 + np.exp(-X @ w))).astype(float)), w, atol=0.15)


def test_the_estimate_uses_the_past_only():
    rng, w = np.random.default_rng(2), e.fitted()
    r, a = rng.random(300) * o.UNIT_MV, rng.random(300) * 1.5
    x = e.estimate(r, a, w)
    r2, a2 = r.copy(), a.copy()
    r2[150:], a2[149:] = 0.5 * o.UNIT_MV, 0.0
    y = e.estimate(r2, a2, w)
    assert np.array_equal(x[:150], y[:150]) and x[150] != y[150]
    y = e.estimate(np.r_[r[:140], r[140:] * 0 + o.UNIT_MV], a, w)            # memory: ten calls, no more
    z = e.estimate(np.r_[r[:100] * 2, r[100:140], r[140:] * 0 + o.UNIT_MV], a, w)
    assert np.array_equal(y[110:], z[110:])


def test_the_same_reading_counts_for_more_after_stimulation():
    w, r = e.fitted(), np.full(60, 0.6 * o.UNIT_MV)
    assert e.estimate(r, np.full(60, 1.5), w)[-1] > e.estimate(r, np.zeros(60), w)[-1] + 0.3


def test_in_the_loop_it_decides_as_offline_and_goes_on_after_a_stop():
    rows = controllers()
    (a, pa), (b, _) = play(rows, 600), play(rows, 600, stop_at=237)
    assert all(np.array_equal(a[m], b[m]) for m in a)
    ruled = [i for i, r in enumerate(rows) if isinstance(r[2], dict)]
    assert len(ruled) == 17 and sum(0 < (a["amp"][i] > 0).mean() < 1 for i in ruled) >= 12
    for i in ruled:
        assert np.array_equal(e.replayed(rows[i][2], a["reading"][i], a["amp"][i]), a["amp"][i])


def test_the_first_controller_is_unchanged():
    rows = [("old", 560, e.FIRST_RULE)]
    (_, plan, _), policy = o.assemble([("onoff", 560, {k: v for k, v in e.FIRST_RULE.items() if k != "kind"})], 600)
    loop, rec = FakeLoop(1), {m: np.zeros(plan.shape) for m in pt.REC + policy.RECORDS}
    policy.observe(loop.start()["lfp"])
    pt.advance(loop, plan, rec, 0, lambda k: None, lambda k: None, policy)
    assert np.array_equal(play(rows, 600)[0]["amp"], rec["amp"]) and rec["amp"].any()


def test_rivals_have_the_controllers_power():
    played = {s: pt.ramped(pt.runs(o.high_at(s, o.call_ms(N))), 1.5, N) for s in e.SCORED["seeds"]}
    rows = e.second_rows(PICK, played)
    assert len(rows) == e.WIDTH["second"] and len(e.first_rows(PICK)) == e.WIDTH["first"]
    for c, s, x in rows:
        if c == "replay":
            assert np.array_equal(x, played[e.next_seed(s)]) and e.next_seed(s) != s
        else:
            assert abs(o.power(x) / o.power(played[s]) - 1) < 1e-6
    assert sorted(e.next_seed(s) for s in played) == sorted(played)


def made_up(rows, gain):
    got = {}
    for c, s, x in rows:
        n = e.TUNE["calls"] if s in e.TUNE["seeds"] else N
        if isinstance(x, dict):
            lo, hi = (0.0, 2.0) if c in ("smart", "old") else (e.FAMILIES[x["family"]]["on"][i] for i in (0, -1))
            x = low.ramped_rows((np.arange(n)[None] + s) % 60 < 48 - 32 * (x["on"] - lo) / (hi - lo), np.array([1.5]))[0]
        beta = np.where(o.high_at(s, o.call_ms(n)), 0.25, 0.1) * (1 - gain.get(c, 0.2) - 0.001 * (s % 7))
        got[c, s] = dict(amp=np.array(x), beta_end=beta, reading=np.random.default_rng(s).random(n) * o.UNIT_MV)
    return got


def test_the_choice_and_the_cost():
    gain = {"off": 0.0, "blind@1.5mA/0.8s": 0.31, **{o.rule_name("long", x): 0.35 for x in e.FAMILIES["long"]["on"]}}
    p = e.choose(made_up(e.tune_rows(), gain))
    assert p["rule"]["family"] == "long" and p["blind"] == [1.5, 40] and set(p["families"]) == set(e.FAMILIES)
    assert e.FAMILIES["long"]["on"][0] < p["rule"]["on"] < e.FAMILIES["long"]["on"][-1]
    assert e.at_target((-1.0, 0.0), (1.4, 1.0), (40.0, 20.0)) == (pytest.approx(-0.5), pytest.approx(30.0))


def test_a_run_over_the_cost_limit_does_not_start(tmp_path, monkeypatch):
    assert e.forecast_s(dict(tune=3.7)) < e.LIMIT_S < e.forecast_s(dict(tune=3.7, first=7.0)) and e.LIMIT_S < e.forecast_s(dict(tune=5.5))
    a, started = argparse.Namespace(out=str(tmp_path), checkpoint_every_s=1.0), []
    for x, v in (("tune", 3.7), ("first", 7.0)):
        os.makedirs(tmp_path / x)
        (tmp_path / x / "table.json").write_text(json.dumps(dict(call_s_median=v)))
    monkeypatch.setattr(e.bw, "code_state", lambda root: dict(twin_dirty=False, twin_commit="x"))
    monkeypatch.setattr(e.o, "pick_of", lambda a: dict(PICK, twin_commit="x"))
    monkeypatch.setattr(e.pt, "run", lambda *args: started.append(1))
    e.simulate(a, "first")
    with pytest.raises(SystemExit, match="over the cost limit"):
        e.simulate(a, "second")
    assert started == [1]


def test_score_reads_a_made_up_run():
    got = made_up(e.first_rows(PICK), {"off": 0.0, "smart": 0.35, "old": 0.28, "told": 0.39})
    got.update(made_up(e.second_rows(PICK, {s: got["smart", s]["amp"] for s in e.SCORED["seeds"]}), {"constant": 0.15, "blind": 0.29, "replay": 0.28}))
    r = e.score(got)
    assert r["verdict"] == "win" and r["following_beta"] == "better" and r["contrasts"]["smart-blind"]["whole"]["n"] == 40
    assert r["contrasts"]["smart-old"]["whole"]["mean"] == pytest.approx(7.0, abs=0.1) and r["follows_the_drive"]["told"][0] > 0.9
    for s in e.SCORED["seeds"]:
        got["blind", s] = got["smart", s]
    assert (e.score(got)["verdict"], e.score(got)["lost_to"]) == ("loss", ["blind"])


def test_a_saved_run_is_checked_against_its_own_readings(tmp_path, monkeypatch):
    rows = [r for r in e.tune_rows() if r[1] == 560]
    monkeypatch.setattr(e, "tune_rows", lambda: rows)
    rec, policy = play(rows, 600)
    os.makedirs(tmp_path / "tune")
    (tmp_path / "tune" / "table.json").write_text(json.dumps(dict(twin_dirty=False, code_changed_during_run=False)))
    a = argparse.Namespace(out=str(tmp_path), checkpoint_every_s=1.0)

    def save():
        np.savez(tmp_path / "tune" / "table.npz", labels=np.array(["%s/%d" % r[:2] for r in rows]), lead=np.zeros((len(rows), 5)), **rec)
    save()
    assert len(e.load(a, "tune")[0]) == 20
    rec["amp"][-1, 300] += 0.24
    save()
    with pytest.raises(SystemExit, match="didn't deliver"):
        e.load(a, "tune")
