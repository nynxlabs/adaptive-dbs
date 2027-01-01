"""The clinical rules under bursting beta: matched constants, the verdict and the score, on made-up records."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from adapters.scenarios import clinical_bursts as cb

N = 1500
PULSES = np.where(np.arange(N) % 5 < 3, 3.0, 2.0)
CI = "ci98.3"


def test_matched_constant_delivers_the_same_power():
    amp = np.random.default_rng(0).uniform(0, 3, N)
    flat = np.full(N, cb.matched_mA(amp, PULSES))
    assert cb.power(flat, PULSES) == pytest.approx(cb.power(amp, PULSES))
    late = amp.copy()
    late[:400] = 0.0        # only the scored seconds, 8 to 30, count
    assert cb.matched_mA(late, PULSES) == cb.matched_mA(amp, PULSES)


def diff(mean, half):
    return {"mean": mean, CI: [mean - half, mean + half]}


@pytest.mark.parametrize("constant, replay, word", [
    ((5, 2), (4, 3), "better"),
    ((5, 2), (4, 5), "unclear"),          # the replay's interval reaches 0
    ((5, 2), (2, 1), "unclear"),          # clearly above, but by less than 3 points
    ((9, 2), (-3, 2), "worse"),           # below one rival is enough
    ((-6, 2), (5, 2), "worse"),
    ((0, 1), (0, 1), "unclear"),
])
def test_verdict(constant, replay, word):
    v = cb.verdict({"constant": diff(*constant), "replay": diff(*replay)})
    assert v["verdict"] == word
    assert v["can_not_be_3_better"] == [r for r, (m, h) in (("constant", constant), ("replay", replay)) if m + h < 3]


def test_score_pairs_by_seed_then_averages_by_signal():
    signal = {s: s % 10 + 1 for s in range(480, 500)}
    rng = np.random.default_rng(1)
    high = {s: rng.random(N) < 0.6 for s in signal}
    remove = {"off": 0.0, **{r: 40.0 for r in cb.MAIN_RULES}, **{f"constant_{r}": 30.0 for r in cb.MAIN_RULES},
              **{f"replay_{r}": 20.0 for r in cb.MAIN_RULES}, "constant_dual": 55.0}
    recs = {}
    for s in signal:
        wave = 1.0 + 0.1 * rng.random(N) + s / 100     # each seed has its own level
        for c, gone in remove.items():
            # signal 1's two seeds are 10 points up and down, which cancels only if they're averaged first
            shift = {480: 10.0, 490: -10.0}.get(s, 0.0) if c == "little" else 0.0
            recs[c, s] = {"beta_arv": wave * (1 - (gone + shift) / 100), "amplitude": np.full(N, 0.0 if c == "off" else 1.25)}
    res = cb.score(recs, signal, PULSES, high)
    little, dual = res["rules"]["little"], res["rules"]["dual"]
    whole = little["minus"]["constant"]["whole"]
    assert whole["n"] == 10 and whole["mean"] == pytest.approx(10) and whole["sd"] == pytest.approx(0, abs=1e-9)
    assert little["minus"]["replay"]["bursts"]["mean"] == pytest.approx(20) and little["verdict"] == "better"
    assert dual["verdict"] == "worse" and dual["worse_than"] == ["constant"]
    assert res["power_pct"]["dual"]["mean"] == pytest.approx(25)
    with pytest.raises(ValueError, match="every condition"):
        cb.score({k: v for k, v in recs.items() if k != ("off", 485)}, signal, PULSES, high)
    recs["dual", 481]["beta_arv"][700] = np.nan
    with pytest.raises(ValueError, match="numbers"):
        cb.score(recs, signal, PULSES, high)
