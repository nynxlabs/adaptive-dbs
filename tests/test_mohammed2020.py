"""The parts of Mohammed, Bayford & Demosthenous (2020) we've built, against printed or hand-worked values."""

import numpy as np
import pytest

from controllers.parkinsons.mohammed2020 import (BANDS_HZ, RULES_GMM, RULES_SVM, band_gain, in_target, mcc, nop,
                                                 premise_certainty, wce)


def test_bands_match_the_list_and_count():
    assert BANDS_HZ[:2] == ((0, 5), (3, 8)) and BANDS_HZ[-1] == (45, 50) and len(BANDS_HZ) == 16
    assert {(18, 23), (21, 26)} <= set(BANDS_HZ)  # Fig. 2 caption, dataset C


@pytest.mark.parametrize("rules,states,count", [(RULES_SVM, 11, 99), (RULES_GMM, 8, 72)])
def test_rule_tables_have_the_printed_size_and_sets(rules, states, count):
    assert len(rules) == states and {len(r) for r in rules} == {9}
    assert sum(map(len, rules)) == count
    assert {c for r in rules for c in r} == {"-3", "-2", "-1", "-0", "0", "1", "2", "3"}


@pytest.mark.parametrize("rules", [RULES_SVM, RULES_GMM])
def test_rules_hold_at_the_target_and_push_the_right_way(rules):
    assert rules[2][4] == "-0"                         # desired sets (A2, B0) and (D2, E0)
    assert rules[0][0] == "-3" and rules[-1][-1] == "3"  # Defuzzification: healthy, falling: less
    assert all(int(a) <= int(b) for r in rules for a, b in zip(r, r[1:]))


def test_premise_is_the_minimum():
    out = premise_certainty([0.2, 0.8], [0.5, 0.0, 1.0])
    np.testing.assert_allclose(out, [[0.2, 0, 0.2], [0.5, 0, 0.8]])


def test_band_gain_ends_and_middle():
    assert band_gain(0, 0.4) == 1.0
    assert band_gain(90, 0.4) == pytest.approx(0.4)
    assert band_gain(45, 3.0) == pytest.approx(2.0)


@pytest.mark.parametrize("f,ratio", [(90.1, 0.5), (-1, 0.5), (10, 0)])
def test_band_gain_refuses_what_we_dont_have(f, ratio):
    with pytest.raises(ValueError):
        band_gain(f, ratio)


def test_target_intervals():
    # made-up states on both sides of each limit
    assert in_target(0.2, "svm") and not in_target(0.1, "svm") and not in_target(0.4, "svm")
    assert in_target(0.05, "gmm") and not in_target(1e-9, "gmm") and not in_target(0.2, "gmm")


def test_metrics_by_hand():
    assert mcc(5, 0, 0, 5) == 1 and mcc(0, 5, 5, 0) == -1
    assert mcc(6, 1, 2, 3) == pytest.approx(16 / np.sqrt(8 * 7 * 4 * 5))
    assert wce(6, 1, 2, 3) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        mcc(5, 5, 0, 0)
    with pytest.raises(ValueError):
        wce(5, 0, 5, 0)
    n = np.int64(100_000)
    assert mcc(n, np.int64(0), np.int64(0), n) == 1     # numpy counts don't overflow
    assert nop(10, 3, 8) == 34
