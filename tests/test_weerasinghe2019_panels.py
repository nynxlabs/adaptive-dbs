"""The panel functions run on tiny populations and give every number they promise. Wiring only."""
import numpy as np
import pytest

from adapters.weerasinghe2019_panels import correlation, curves, fraction, negfreq, random_z

SMALL = {"n": 300, "dt": 0.001, "settle_s": 4.0, "frequencies": "quantile", "start": "synchronized", "n_phases": 12,
         "intensity": 0.04}


def feats(out):
    return dict(zip(out["features"]["x"], out["features"]["y"]))


def test_curves_follow_the_reduced_model():
    f = feats(curves(SMALL | {"rho": [0.5, 0.9], "z": {"b": [-1]}}, 0))
    assert f["worst_arc_error"] < 0.3 and f["worst_prc_error"] < 0.3
    assert f["worst_min_phase_off"] <= 30 and f["arc_50_over_90"] > 1


def test_random_phase_responses_have_the_asked_harmonics():
    rng = np.random.default_rng(0)
    for h in (1, 2, 3, 4):
        z = random_z(rng, h)
        assert sum(a != 0 and b != 0 for _, a, b in z.modes()) == h and z.a0 != 0


def test_correlation_is_one_for_a_single_harmonic_in_theory():
    f = feats(correlation(SMALL | {"rho": [0.4, 0.6, 0.8], "curves": 3}, 0))
    assert f["median_1_theory"] == pytest.approx(1)
    assert {f"median_{h}" for h in (1, 2, 3, 4)} <= set(f)


def test_fraction_gives_every_correlation():
    f = feats(fraction(SMALL | {"rho": [0.4, 0.9], "z": {"a0": 2, "b": [-1]}, "intensity": 300.0,
                                "fractions": [0.5, 1.0]}, 0))
    assert {"r_40_f050", "r_90_f100", "min_off_270_90", "weakening_half", "shift_with_synchrony"} <= set(f)


def test_negative_power_is_small_without_noise_and_a_share():
    f = feats(negfreq({"trials": 4, "batch": 3, "n": 10, "dt": 0.001, "sample_s": 0.004, "seconds": 2.0,
                       "k_units": "per_s"}, 0))
    assert 0 <= f["median"] <= f["p90"] <= f["max"] < 0.5
