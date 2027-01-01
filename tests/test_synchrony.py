"""Synchrony and tremor-band measures (Shi, Du & Wang 2021, 2.4) on signals with known answers."""
import numpy as np
import pytest

from adapters import synchrony as sy


def test_voltage_synchrony_limits():
    rng = np.random.default_rng(0)
    one = rng.normal(size=20000)
    assert sy.voltage_synchrony(np.tile(one, (10, 1))) == pytest.approx(1.0)
    assert sy.voltage_synchrony(rng.normal(size=(10, 20000))) == pytest.approx(0.1, abs=0.01)   # 1/N
    assert sy.voltage_synchrony(np.stack([one, -one])) == pytest.approx(0.0, abs=1e-12)
    # each cell's own resting level doesn't count
    assert sy.voltage_synchrony(one + np.arange(10)[:, None]) == pytest.approx(1.0)
    assert np.isnan(sy.voltage_synchrony(np.ones((3, 5))))


def test_spike_synchrony():
    train = np.arange(2.0, 1000.0, 50.0)
    assert sy.spike_synchrony([train] * 10, 0.0, 1000.0) == pytest.approx(1.0)
    # by hand: two cells, 2 bins, one spike each in different bins
    assert sy.spike_synchrony([[1.0], [6.0]], 0.0, 10.0) == pytest.approx(0.0)
    # by hand: 4 bins, cells spike in bins {0, 1} and {0, 2}: var(1, .5, .5, 0) / .25
    assert sy.spike_synchrony([[0.0, 5.0], [4.9, 10.0]], 0.0, 20.0) == pytest.approx(0.125 / 0.25)
    # spikes outside the window, its end included, aren't counted
    assert sy.spike_synchrony([[0.0, 20.0, 99.0], [0.0, -3.0]], 0.0, 20.0) == pytest.approx(1.0)
    assert np.isnan(sy.spike_synchrony([[], []], 0.0, 100.0))
    with pytest.raises(ValueError):
        sy.spike_synchrony([[1.0]], 0.0, 4.0)


def two_tones(offset=0.0):
    t = np.arange(0.0, 4000.0, 1.0)             # 4 s at 1 kHz: 0.25 Hz bins
    return offset + 2.0 * np.sin(2 * np.pi * 5 * t / 1000) + np.sin(2 * np.pi * 20 * t / 1000)


def test_tremor_measures_on_two_tones():
    f, p = sy.population_spectrum(two_tones(), 1.0, remove_mean=False)
    assert sy.tremor_oscillation_index(f, p) == pytest.approx(0.8)          # 4 / (4 + 1)
    assert sy.peak_tremor_power(f, p, total_band=(0, 30)) == pytest.approx(0.8)
    assert sy.peak_tremor_power(f, p, total_band=(0, 10)) == pytest.approx(1.0)


def test_leaving_the_mean_in_swamps_the_index():
    f, raw = sy.population_spectrum(two_tones(-60.0), 1.0, remove_mean=False)
    _, centred = sy.population_spectrum(two_tones(-60.0), 1.0, remove_mean=True)
    assert sy.tremor_oscillation_index(f, raw) == pytest.approx(2.0 / (3600 + 2.5), rel=1e-6)
    assert sy.tremor_oscillation_index(f, centred) == pytest.approx(0.8)


def test_open_choices_have_no_defaults():
    with pytest.raises(TypeError):
        sy.population_spectrum(two_tones(), 1.0)
    f, p = sy.population_spectrum(two_tones(), 1.0, remove_mean=True)
    with pytest.raises(TypeError):
        sy.peak_tremor_power(f, p)
    with pytest.raises(ValueError):
        sy.tremor_oscillation_index(f[:4], p[:4])       # nothing above 0.75 Hz
