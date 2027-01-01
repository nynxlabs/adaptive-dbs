# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""studies/predictive_timing_low.py: the blind patterns, their power, the choice and the rule."""
import os
import sys

import numpy as np
import pytest

TWIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [TWIN, os.path.join(TWIN, "studies")]
import predictive_timing as pt
import predictive_timing_low as low
from fleming_twin import network
from predictive_timing import sig

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(network.UPSTREAM, "burst_times_1.txt")),
                                reason="upstream not fetched")


@pytest.fixture(scope="module")
def screen():
    return low.screen_copies()


@pytest.fixture(scope="module")
def final():
    return low.final_copies((1.65, 60))


def test_the_new_seeds_are_new_and_play_every_signal_twice(screen, final):
    old, new = {s for _, s in screen[0]}, {s for _, s in final[0]}
    assert old == set(range(440, 450)) and new == set(range(450, 470))
    assert sorted(f["signal"] for f in final[2].values()) == sorted(2 * list(range(1, 11)))
    assert len(screen[0]) == 110 and len(final[0]) == 100


def test_the_followed_patterns_are_the_first_studys():
    want, facts = pt.patterns(453, low.FULL)
    got, win = low.followed(453)
    assert list(win) == facts["window"]
    for c in low.CONDITIONS[:-1]:
        assert np.array_equal(got[c], want[c if c == "off" else c + "@1.5"]), c


def test_every_blind_pattern_has_the_power_the_ramps_and_its_period(screen, final):
    w = low.weights()
    for (labels, plan, facts), n in ((screen, 600), (final, 1500)):
        for (c, s), x in zip(labels, plan, strict=True):
            if not c.startswith("blind"):
                continue
            f = facts[str(s)]
            k0, k1 = f["window"]
            assert abs(pt.power(x[k0:k1], w[k0:k1]) / (f.get("target_mA2") or f["power_mA2"]["on_time"]) - 1) < 1e-6
            assert not x[:k0].any() and not x[k1:].any() and x[k1 - 1] == 0
            assert np.abs(np.diff(x, prepend=0, append=0)).max() <= pt.STEP_MA + 1e-9
            nominal, period = (1.65, 60) if c == "blind" else next(b for b in low.BLIND if low.name_of(b) == c)
            assert abs(x.max() - nominal) < 0.03
            mid = x[k0 + period:k1 - pt.RAMP_CALLS]     # the phase may cut the first block short
            assert np.allclose(mid[period:], mid[:-period])


def test_blind_means_blind():
    """The pattern depends on the seed's phase, the window and the power, never on the drive inside the window."""
    x, _ = low.blind((1.5, 60), 450, 20, 1450, 1.2, 1500)
    y, _ = low.blind((1.5, 60), 451, 20, 1450, 1.2, 1500)
    assert not np.array_equal(x, y)
    r = []
    for s in low.FINAL["seeds"]:
        pats, (k0, k1) = low.followed(s)
        b, _ = low.blind((1.5, 60), s, k0, k1, 1.2, 1500)
        r.append(np.corrcoef(b[k0:k1], pats["on_time"][k0:k1])[0, 1])
    assert abs(np.mean(r)) < 0.1


def test_the_choice_reads_only_the_screen(screen):
    labels, plan, facts = screen
    want = low.BLIND[6]
    got = {(c, s): dict(amp=x, beta_end=np.full(600, 1.0 if c == "off" else 0.6 if c == low.name_of(want) else 0.7))
           for (c, s), x in zip(labels, plan, strict=True)}
    p = low.choose(got, facts)
    assert tuple(p["pick"]) == want and np.isclose(p["suppression"][low.name_of(want)]["mean"], 40.0)


def d(mean, lo, hi):
    return dict(mean=mean, ci95=[lo, hi])


@pytest.mark.parametrize("const, blind, want, lost", [
    (d(24, 21, 27), d(6, 3, 9), "win", []),
    (d(24, 21, 27), d(3, 0.1, 5.9), "win", []),
    (d(24, 21, 27), d(2.9, 1, 4.8), "unclear", []),         # better, but by less than 3
    (d(24, 21, 27), d(4, -1, 9), "unclear", []),
    (d(24, 21, 27), d(1, -0.9, 2.9), "loss", ["blind"]),    # can't be 3 points better
    (d(1, -0.9, 2.9), d(6, 3, 9), "loss", ["constant"]),
    (d(-5, -7, -3), d(-5, -7, -3), "loss", ["constant", "blind"]),
])
def test_the_rule(const, blind, want, lost):
    assert low.verdict(const, blind) == (want, lost)


def test_score_reads_a_made_up_run(final):
    labels, plan, facts = final
    got = {}
    for (c, s), x in zip(labels, plan, strict=True):
        high = pt.drive_high(sig.burst_signal(s), 1500)
        got[c, s] = dict(amp=x, beta_end=np.where(np.roll(high, 6), 0.25 * (1 - np.roll(x, 6) / 4), 0.08))
    r = low.score(got, facts)
    assert r["verdict"] == "win" and r["contrasts"]["on_time-blind"]["whole"]["n"] == 10
    assert r["largest_power_gap_pct"] < 0.2
    per = {c: np.array(v) for c, v in r["per_seed_suppression"].items()}
    diff = per["on_time"] - per["blind"]                     # seeds 450+i and 460+i share a signal
    assert np.isclose(r["contrasts"]["on_time-blind"]["whole"]["sd"], ((diff[:10] + diff[10:]) / 2).std(ddof=1))
    for s in low.FINAL["seeds"]:
        got["blind", s] = got["on_time", s]
    assert low.score(got, facts)["verdict"] == "loss"


def test_cost_leaves_out_pauses():
    c = low.cost(dict(call_s_median=2.0, wall_s=99999.0))     # wall time holds every pause, in the setup too
    assert c["total_s"] == (2 * 430 + 2100) * 2.0 == c["screen_s"] + c["final_s"] < low.LIMIT_S
    assert low.cost(dict(call_s_median=3.1))["total_s"] > low.LIMIT_S
