"""The parts of Siddique, Zhang & An (2023) we've built, against printed or hand-worked values."""

import numpy as np
import pytest

from controllers.parkinsons.siddique2023 import (LAYERS, NOISE_MS, Confusion, add_timing_noise,
                                                 bounded_relu, split_sizes)


def test_bounded_relu_goes_from_ramp_to_step():
    x = [-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0]
    np.testing.assert_allclose(bounded_relu(x, 0.0), [0, 0, 0.25, 0.5, 0.75, 1, 1])
    np.testing.assert_allclose(bounded_relu(x, 0.25), [0, 0, 0, 0.5, 1, 1, 1])
    np.testing.assert_allclose(bounded_relu(x, 0.5), [0, 0, 0, 1, 1, 1, 1])


def test_bounded_relu_refuses_alpha_outside_the_ramp():
    with pytest.raises(ValueError):
        bounded_relu([0.0], 0.6)


def test_noise_leaves_zeros_and_the_input_alone():
    times = np.array([[12.0, 0.0, 900.0], [0.0, 0.0, 2400.0]])
    before = times.copy()
    noisy = add_timing_noise(times, 7.0, 0.0, np.random.default_rng(0))
    np.testing.assert_array_equal(noisy, [[19.0, 0.0, 907.0], [0.0, 0.0, 2407.0]])
    np.testing.assert_array_equal(times, before)


@pytest.mark.parametrize("mean,sd", NOISE_MS.values())
def test_noise_has_the_stated_mean_and_sd(mean, sd):
    n = 200_000
    shift = add_timing_noise(np.full(n, 1000.0), mean, sd, np.random.default_rng(1)) - 1000.0
    assert abs(shift.mean() - mean) < 5 * sd / n**0.5
    assert abs(shift.std() - sd) < 5 * sd / (2 * n) ** 0.5


def test_split_sizes_are_the_printed_ones():
    assert split_sizes("60-40") == (18_000, 12_000)
    assert split_sizes("75-25") == (22_500, 7_500)
    assert split_sizes("90-10") == (27_000, 3_000)


def test_layer_counts_match_their_names():
    assert all(len(layers) == int(name[0]) for name, layers in LAYERS.items())


def test_measures_on_a_hand_worked_case():
    m = Confusion(tn=40, fp=10, fn=20, tp=30).measures()
    expected = {"ACC": 0.7, "MCR": 0.3, "Precision": 0.75, "Recall": 0.6, "Specificity": 0.8,
                "FPR": 0.2, "FNR": 0.4, "F1": 60 / 90, "MCC": 1000 / 6_000_000**0.5}
    assert m == pytest.approx(expected)


def test_measures_take_numpy_counts_and_refuse_undefined_ones():
    counts = dict(tn=5900, fp=100, fn=50, tp=5950)
    small = Confusion(**{k: np.int32(v) for k, v in counts.items()}).measures()
    assert small == Confusion(**counts).measures() and 0 < small["MCC"] < 1
    with pytest.raises(ZeroDivisionError):
        Confusion(tn=np.int64(5), fp=np.int64(0), fn=np.int64(3), tp=np.int64(0)).measures()
