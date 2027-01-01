"""The clinical rules under a slowly changing beta: the drive, the replay pairs, the interval and the score."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from adapters.scenarios import clinical_slow as cs

N = 4500
PULSES = np.where(np.arange(N) % 5 < 3, 3.0, 2.0)
SEEDS = list(range(640, 660))


def test_the_first_start_is_the_printed_schedule_and_the_others_follow_15_s_apart():
    assert cs.changes(0, 130.0) == [(0, False), (10, True), (40, False), (70, True), (100, False)]   # section 2.2.2
    assert cs.changes(1, 90.0) == [(0, False), (25, True), (55, False), (85, True)]
    t = np.arange(0, 90, 0.02)
    for g in range(4):
        steps = cs.changes(g, 90.0)
        assert len(steps) == 4                                     # three changes in every run
        for (a, up), (b, _) in zip(steps, [*steps[1:], (90.0, None)], strict=True):
            assert (cs.is_high(g, t[(t >= a - 1e-9) & (t < b - 1e-9)]) == up).all()
        assert (cs.is_high(g, t) == cs.is_high(0, t - 15.0 * g)).all()
    share = [cs.is_high(g, t[t >= 8]).mean() for g in range(4)]
    assert np.mean(share) == pytest.approx(0.5, abs=1e-3)


def test_every_trace_is_replayed_once_on_a_drive_15_s_away():
    after, start = cs.donors(SEEDS), cs.starts(SEEDS)
    assert sorted(after.values()) == SEEDS and all(s != d for s, d in after.items())
    ahead = [(start[d] - start[s]) % 4 for s, d in after.items()]
    assert sorted(ahead) == [1] * 10 + [3] * 10
    t = np.arange(8, 90, 0.02)
    for s, d in after.items():
        assert abs(np.corrcoef(cs.is_high(start[s], t), cs.is_high(start[d], t))[0, 1]) < 0.08
    for n in (4, 8, 12, 24):
        assert sorted(cs.donors(range(n)).values()) == list(range(n))
    with pytest.raises(ValueError, match="multiples of 4"):
        cs.starts(range(18))


def test_the_interval_leaves_out_what_the_design_fixes():
    from scipy.stats import t
    block = cs.blocks(SEEDS)
    groups = sorted(set(block.values()))
    assert groups == [(g, d) for g in range(4) for d in (1, 3)]
    size = {g: sum(b == g for b in block.values()) for g in groups}
    assert sorted(size.values()) == [2] * 4 + [3] * 4
    noise = dict(zip(SEEDS, np.random.default_rng(0).normal(size=20), strict=True))
    a = cs.blocked_ci(noise, block)
    # 50 points a start and 20 more for a donor ahead: 10 seeds each way
    b = cs.blocked_ci({s: x + 50.0 * block[s][0] + 20.0 * (block[s][1] == 1) for s, x in noise.items()}, block)
    assert a["df"] == 12 and b["sd"] == pytest.approx(a["sd"]) and b["mean"] == pytest.approx(a["mean"] + 85)
    by_hand = np.sqrt(sum((size[g] - 1) * np.var([noise[s] for s in SEEDS if block[s] == g], ddof=1) for g in groups) / 12)
    half = t.ppf(1 - 0.05 / 6, 12) * by_hand / np.sqrt(20)
    assert a["sd"] == pytest.approx(by_hand) and a["ci98.3"][1] - a["mean"] == pytest.approx(half)


def test_the_matched_constant_has_the_rules_power_over_the_scored_seconds():
    amp = np.random.default_rng(0).uniform(0, 3, N)
    flat = np.full(N, cs.matched_mA(amp, PULSES))
    assert cs.power(flat, PULSES, cs.SCORED_S) == pytest.approx(cs.power(amp, PULSES, cs.SCORED_S))
    amp[:400] = 0.0          # before 8 s: not scored
    assert cs.matched_mA(amp, PULSES) == flat[0]


def made_up(remove, ratio=3.0):
    rng, start = np.random.default_rng(1), cs.starts(SEEDS)
    high = {s: cs.is_high(g, (np.arange(N) + 1) * 0.02 - 0.15) for s, g in start.items()}
    recs = {}
    for s in SEEDS:
        wave = np.where(high[s], ratio, 1.0) * (1 + 0.1 * rng.random(N))
        for c, gone in remove.items():
            lost = gone + rng.normal(scale=0.5)
            recs[c, s] = {"beta_arv": wave * (1 - (lost if c != "off" else 0.0) / 100),
                          "amplitude": np.where(high[s], 1.5, 1.0) * (c != "off")}
    return recs, high


def test_score_calls_each_rule_and_splits_high_from_low():
    remove = {"off": 0.0, **{r: 40.0 for r in cs.MAIN_RULES}, **{f"constant_{r}": 30.0 for r in cs.MAIN_RULES},
              **{f"replay_{r}": 20.0 for r in cs.MAIN_RULES}, "replay_dual": 39.0}
    recs, high = made_up(remove)
    res = cs.score(recs, PULSES, high)
    assert {r: v["verdict"] for r, v in res["rules"].items()} == {"little": "better", "dual": "unclear"}
    m = res["rules"]["little"]["minus"]["replay"]
    assert m["whole"]["mean"] == pytest.approx(20, abs=0.6) and m["low"]["mean"] == pytest.approx(20, abs=0.6)
    assert res["drive"]["works"] and res["drive"]["high_over_low"]["mean"] == pytest.approx(3, rel=0.02)
    assert res["power_pct"]["dual"]["high"]["mean"] == pytest.approx(36) and res["power_pct"]["dual"]["low"]["mean"] == pytest.approx(16)
    assert res["rules"]["dual"]["amplitude_mean"]["high"] == pytest.approx(1.5)


def test_no_verdict_if_beta_ignores_the_drive_and_no_score_with_holes():
    remove = {c: 0.0 if c == "off" else 10.0 for c in cs.LABELS}
    recs, high = made_up(remove, ratio=1.5)
    res = cs.score(recs, PULSES, high)
    assert not res["drive"]["works"] and all(v["verdict"].startswith("none") for v in res["rules"].values())
    with pytest.raises(ValueError, match="every condition"):
        cs.score({k: v for k, v in recs.items() if k != ("off", 645)}, PULSES, high)
    recs["dual", 641]["beta_arv"][700] = np.nan
    with pytest.raises(ValueError, match="numbers"):
        cs.score(recs, PULSES, high)
