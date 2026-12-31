"""The panel entries run and give every number they promise, on scaled connections (``nu_scale``), and
the measures give known answers on made-up signals. Wiring only: none of it scores the plant."""
import math

import numpy as np
import pytest

from plants.parkinsons.vanalbada2009 import panels
from plants.parkinsons.vanalbada2009.states import CYCLES, TABLE3, gpe_lesion

W = {"nu_scale": 0.85}


def feats(out):
    f = out["features"]
    assert len(f["x"]) == len(set(f["x"])) == len(f["y"])
    return dict(zip(f["x"], f["y"]))


@pytest.mark.parametrize("value, printed, want", [
    (5.64, "5.6", 0.4), (-5.2, "-5.0", 2), (134, "130", 0.4), (0.425, "0.42", 0.5), (0.0, "0", 0),
    (0.05, "0", 0.5), (10.4, "10", 0.4), (0.0425, "0.042", 0.5)])
def test_units_off(value, printed, want):
    assert panels.units_off(value, printed) == pytest.approx(want)


def test_count_off_counts_what_is_missing():
    pairs = [(1.04, "1.0"), (1.06, "1.0"), (math.nan, "1.0"), (0.96, "1.0"), (0.996, "1.0")]
    assert panels._count_off(pairs) == 3 and panels._count_off(pairs, 1.0) == 1
    assert panels.rounds_to(0.0, "0") and panels.rounds_to(-3.04, "-3.0") and not panels.rounds_to(96, "100")


def test_states_change_only_what_the_captions_say():
    a = TABLE3["a"]
    changed = {c: {k for k in p.nu if p.nu[k] != a.nu[k]} | {k for k in p.theta if p.theta[k] != a.theta[k]}
               for c, p in TABLE3.items()}
    assert changed["a"] == set() and changed["b"] == {"d1e", "d2e", "d1", "d2"} and changed["o"] == {"ze"}
    assert changed["j"] == changed["g"] | {"d1d1", "d2d2"}
    assert changed["h"] == changed["g"] | {"p2p2", "p2d2", "p2", "z"}
    assert [p.phi_n for p in CYCLES.values()] == [30, 30, 20, 30]
    assert gpe_lesion(0.5).nu["zp2"] == pytest.approx(0.5 * a.nu["zp2"]) and gpe_lesion(0.5).nu["p2z"] == a.nu["p2z"]


def test_rates():
    f = feats(panels.rates(W | {"printed": {c: ["1.0"] * 8 for c in "abh"}, "phi_n": [5, 10]}, 0))
    assert f["off_other"] == f["off_b"] and {"a_e", "h_r", "n_fixed_points", "least_rise_with_drive"} <= set(f)


def test_gains():
    g = {"healthy": {"direct": "1.0"}, "full_pd": {"direct": "1.0"}}
    f = feats(panels.gains(W | {"printed": g, "lesion": 0.5}, 0))
    assert {"off_healthy", "off_full_pd", "lesion_gee_plus_gei", "lesion_largest_loop_ratio"} <= set(f)


def test_instabilities():
    printed = {"ee": ["1.0", "0", None, None], "p2z": ["1.0", "1.0", "1.0", "1.0"]}
    f = feats(panels.instabilities(W | {"printed": printed, "known": ["ee"], "unbounded": ["ee"], "max_units_off": 1.0}, 0))
    assert (f["n_known"], f["n_upper"], f["n_lower_f"]) == (2, 1, 1) and f["p2z_lower"] < f["p2z_upper"]


def test_linear_spectra():
    f = feats(panels.linear_spectra(W, 0))
    assert f["total_a"] == pytest.approx(100) and 0 < f["theta_h"] < f["theta_h_below_50hz"] < 100
    assert {"alpha_hz_a", "alpha_hz_c", "alpha_hz_h", "alpha_c", "unstable_total"} <= set(f)


def test_limit_cycles_give_nothing_where_the_activity_dies_out():
    c = W | {"printed": {k: {"ese": "1.0"} for k in "abcd"}, "max_units_off": 1.0, "dt": 1e-3, "settle_s": 2.0,
             "measure_s": 2.0, "kick_mv": 1.0, "min_sd": 1e9, "min_sd_ratio": 0.5}
    f = feats(panels.limit_cycles(c, 0))
    assert math.isnan(f["a_hz"]) and math.isnan(f["a_antiphase_miss_deg"]) and f["a_ese"] > 0


def test_peak_and_phase_on_made_up_waves():
    t = np.arange(20_000) * 1e-3
    x, y = np.sin(2 * np.pi * 5.13 * t), np.sin(2 * np.pi * 5.13 * t - np.pi / 3)
    assert panels._peak_hz(x + 0.3 * np.sin(2 * np.pi * 20 * t), 1e-3, 1, 100) == pytest.approx(5.13, abs=0.02)
    assert panels._phase_deg(x, y, 5.13, 1e-3) == pytest.approx(60, abs=0.5)


def test_noise_spectra():
    c = W | {"printed": {"beta_h_z": "12", "beta7_a_p2": "36"}, "dt": 1e-3, "noise_sd": 2.0, "lanes": 3,
             "epochs": 3, "epoch_s": 2.0, "settle_s": 1.0, "z_value": 2.73, "z_direction": 1.96}
    f = feats(panels.noise_spectra(c, 0))
    assert f["up_beta_h_z"] == -f["down_beta_h_z"] and f["fit_beta_h_z"] >= 0 and f["sd_ratio_a_e"] == 1
    assert all(math.isfinite(v) for k, v in f.items() if k.startswith(("least", "up", "down", "fit")))


def test_band_shares_and_clear_changes():
    rng = np.random.default_rng(0)
    f, S = panels._epochs(rng.standard_normal((60_000, 40)), 1e-3, 2.0, "none")
    assert f[1] == 0.5 and panels._share(f, S, 15, 25).mean() == pytest.approx(10 / 499, rel=0.05)
    d = np.array([1.0, 1.2, 0.8, 1.1])
    assert panels._clear(d, 1.96) > 1 and panels._clear(-d, 1.96) < -1 and abs(panels._clear(d - d.mean(), 1.96)) < 1e-9


def test_total_hz_changes_only_what_a_share_is_a_share_of():
    f = np.arange(0.0, 100.0, 0.5)
    S = np.ones_like(f)
    assert panels._share(f, S, 3, 7, **panels._total({"total_hz": [0.2, 49.6]})) == pytest.approx(8 / 99)   # 0.5 to 49.5 Hz
    assert panels._share(f, S, 3, 7, **panels._total({})) == panels._share(f, S, 3, 7)
    a, b = feats(panels.linear_spectra(W, 0)), feats(panels.linear_spectra(W | {"total_hz": [0.2, 49.6]}, 0))
    assert {k for k in a if a[k] != b[k]} == {f"{band}_{c}" for band in ("theta", "alpha", "beta") for c in "abcdfh"}
    c = W | {"printed": {}, "dt": 1e-3, "noise_sd": 2.0, "lanes": 2, "epochs": 2, "epoch_s": 2.0, "settle_s": 0.5,
             "z_value": 2.73, "z_direction": 1.96, "report_windows": ["welch"]}
    a, b = feats(panels.noise_spectra(c, 0)), feats(panels.noise_spectra(c | {"total_hz": [0.2, 49.6]}, 0))
    assert a["beta7_a_e"] == b["beta7_a_e"] and a["sd_ratio_h_e"] == b["sd_ratio_h_e"]
    assert a["beta_a_e"] != b["beta_a_e"] and "beta_welch_a_e" in b


def test_early_response_reads_a_made_up_sequence():
    x = np.concatenate([np.zeros(5), np.full(10, 1.0), np.full(8, -2.0), np.full(9, 0.5)])
    assert panels.early_response(x, 1e-3) == {"onset_ms": 6, "down_ms": 16, "up_ms": 24}
    assert math.isnan(panels.early_response(np.zeros(9), 1e-3)["onset_ms"])


@pytest.mark.parametrize("into", ["phi_e", "Q_e"])
def test_transient(into):
    c = W | {"dt": 1e-3, "early_s": 0.06, "pulse_s": 0.01, "pulse_rate": 60.0, "pulse_into": into}
    f = feats(panels.transient(c, 0))
    assert f["a_p2_peak"] > 0 and {"a_onset_ms", "a_down_ms", "a_up_ms", "c_p2_trough", "c_z_peak"} <= set(f)
    wave = panels._pulse(TABLE3["a"], c, 1000)
    assert wave.sum() * 1e-3 == pytest.approx(0.6, rel=0.01)       # both readings carry the same area
