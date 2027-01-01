"""The Sermon 2024 panel measures on made-up signals, and every panel once on a toy network (no coupling),
so nothing here says how the paper's model behaves."""
import numpy as np
import pytest

from adapters import sermon2024_panels as P

TOY = {"n": 5, "k_mu": 0.0}
SMALL = {"n_trials": 2, "workers": 2, "off_s": 2, "on_s": 12, "overrides": TOY}


def test_eq_7():
    assert P.erna_target([0.0, 1e9]).tolist() == [340.0, 260.0]


@pytest.mark.parametrize("hz", [300.0, 40.0])
def test_peaks(hz):
    t = np.arange(20_000) / P.RATE_HZ
    x = 0.3 + np.cos(2 * np.pi * hz * t)
    start, f, p = P.windows_psd(x)
    assert len(start) == 39 and start[1] == 0.05 and f[1] == pytest.approx(9.765625)
    assert np.all(np.abs(P.peak(f, p, P.ANY) - hz) <= 5)
    assert P.peak(f, p, P.FIT_BAND).min() >= 240
    assert P.off_peak(x) == pytest.approx(hz, abs=0.5)


@pytest.mark.parametrize("entry, config", [
    (P.fit, {}), (P.frequency, {"rates_hz": [130, 150, 180]}), (P.amplitude, {"levels": [0.8, 1.0, 1.1]}),
    (P.bursts, {"n_bursts": 5, "n_pulses": 10}), (P.lowrate, {}),
    (P.sessions, {"windows_s": [[10, 24], [40, 54]], "total_s": 70, "snr_db": 20, "n_trials": 1}),
    (P.slice_, {}), (P.selfterm, {"norms": ["mean", "others"], "slice": {"off_s": 2, "on_s": 12}})])
def test_panels_run(entry, config):
    out = entry({**SMALL, **config}, 0)
    for series in out.values():
        assert len(series["x"]) == len(series["y"]) > 0
        assert np.isfinite(series["y"]).all()
    assert out["features"] == entry({**SMALL, **config}, 0)["features"]


def test_variants_run():
    base = P.VARIANTS
    assert base["no_f3"]["overrides"]["f"] == (-0.780, 0.198, 0.302, 0.0, 0.998)
    for kw in base.values():
        P.SermonPlant(kw)
