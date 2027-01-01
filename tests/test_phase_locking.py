"""adapters/phase_locking.py on signals and spike trains whose answers are known."""
import numpy as np
import pytest

pytest.importorskip("scipy")

from adapters import phase_locking as pl  # noqa: E402

DT = 0.5
T = np.arange(0, 6000, DT)


def wave(hz, amp=1.0, shift=0.0):
    return amp * np.cos(2 * np.pi * hz * T / 1000 - shift)


def test_psd_is_the_mean_of_the_cells_spectra():
    # opposite phases cancel in a mean voltage, not in a mean spectrum
    f, p = pl.population_psd(np.array([wave(20), wave(20, shift=np.pi)]) - 60.0, DT)
    assert f[1] == pytest.approx(0.5) and pl.peak_frequency(f, p) == 20.0
    assert p.sum() * 0.5 == pytest.approx(0.5, rel=1e-3)            # a unit sine's variance
    np.testing.assert_allclose(p, pl.population_psd(wave(20), DT)[1], atol=1e-9)
    with pytest.raises(ValueError):
        pl.population_psd(wave(20)[:100], DT)


def test_peak_is_looked_for_in_the_beta_band_only():
    f, p = pl.population_psd(wave(5, 10) + wave(24), DT)
    assert pl.peak_frequency(f, p) == 24.0


def test_band_power():
    f, p = np.arange(0, 100, 0.5), np.full(200, 3.0)
    assert pl.band_power(f, p, 20, how="mean") == pytest.approx(3.0)
    assert pl.band_power(f, p, 20, how="integral") == pytest.approx(11 * 0.5 * 3)
    with pytest.raises(ValueError):
        pl.band_power(f, p, 20, how="sum")


def test_phase_follows_the_mean_voltage_and_ignores_other_bands():
    v = np.array([wave(20), wave(20)]) + wave(3, 5) - 60.0
    phase = pl.instantaneous_phase(v, DT, 20.0)
    mid = (T > 1000) & (T < 5000)
    want = np.exp(1j * 2 * np.pi * 20 * T / 1000)
    assert np.abs(np.exp(1j * phase) - want)[mid].max() < 0.02      # zero phase shift
    with pytest.raises(ValueError):
        pl.instantaneous_phase(v, DT, 4.0)


def test_vectors():
    phase = np.angle(np.exp(1j * 2 * np.pi * 20 * T / 1000))
    locked = np.arange(1012.5, 5000, 50.0)                          # a quarter period after each peak
    opposite = np.array([1000.0, 1025.0])
    spikes = [locked, opposite, np.array([]), np.array([99999.0])]
    z = pl.cell_vectors(spikes, phase, DT)
    assert abs(z[0]) == pytest.approx(1) and np.angle(z[0]) == pytest.approx(np.pi / 2)
    assert abs(z[1]) == pytest.approx(0, abs=1e-9) and np.isnan(z[2]) and np.isnan(z[3])
    assert abs(pl.population_vector(spikes, phase, DT, over="cells")) == pytest.approx(0.5)
    n = len(locked)
    assert abs(pl.population_vector(spikes, phase, DT, over="spikes")) == pytest.approx(n / (n + 2))
    moved = pl.cell_vectors([locked + 300.0], phase, DT, t_start=300.0)
    assert moved[0] == pytest.approx(z[0])
    assert np.isnan(pl.population_vector([[]], phase, DT, over="cells"))
    with pytest.raises(ValueError):
        pl.population_vector(spikes, phase, DT, over="all")
    for over in ("cells", "spikes"):
        with pytest.raises(ValueError, match="per cell"):
            pl.population_vector(locked, phase, DT, over=over)      # one flat array isn't a population


def test_bursts():
    s = np.array([0, 20, 40, 60, 200, 210, 220, 400, 405, 410, 415, 420])   # 4 at the limit, 3, 5 spikes
    assert pl.find_bursts(s) == [(0, 3), (7, 11)]
    for start in 0.025 * np.arange(4000):                           # 20 ms apart on a 0.025 ms clock
        assert pl.find_bursts(start + np.array([0.0, 20.0, 40.0, 60.0])) == [(0, 3)]
    m = pl.burst_metrics(s, 2000.0)
    assert m["burst_rate_hz"] == pytest.approx(1.0)
    assert m["intra_burst_rate_hz"] == pytest.approx((50 + 200) / 2)
    assert pl.burst_metrics(np.arange(0, 1000, 25.0), 1000.0)["cv_isi"] == pytest.approx(0)
    assert pl.find_bursts([1, 2, 3]) == [] and np.isnan(pl.burst_metrics([], 1000.0)["cv_isi"])
