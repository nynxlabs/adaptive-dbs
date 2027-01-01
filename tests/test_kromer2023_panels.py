"""The Kromer 2023 panels: the rules that read a response, on made-up curves, and a tiny run of each panel."""
from __future__ import annotations

import numpy as np
import pytest

from adapters import kromer2023_panels as K

TINY = {"n_trials": 1, "n_sims": 1, "n_pulses": 2, "period_ms": 1200, "lead_ms": 50, "count_ms": 100, "workers": 2,
        "stn_width_hz": 1.0, "gpe_width_hz": 2.0, "networks": ["N", "D"], "ds": [0.0, 0.1, 0.15, 0.2], "lags_ms": [10, 35, 190]}


def bump(at, width, size):
    return size * np.exp(-0.5 * ((np.arange(400) - at) / width) ** 2)


def resp(y, base):
    return {"y": base + y, "base": base, "se": 0.002}


def test_stn_rule_finds_two_excitations_and_a_long_inhibition():
    y = bump(8, 2, 0.08) + bump(32, 5, 0.05) - bump(110, 25, 0.012)
    f = K.stn_features(resp(y, 0.0125))
    assert f["sequence"] == 1 and (f["t_early"], f["t_late"]) == (8, 32)
    assert 2 <= f["onset"] <= 6 and f["inh_ms"] > f["late_exc_ms"] > 0
    assert K.stn_features(resp(bump(8, 2, 0.08) - bump(110, 25, 0.012), 0.0125))["sequence"] == 0      # one peak
    assert K.stn_features(resp(bump(8, 2, 0.08) + bump(32, 5, 0.05), 0.0125))["sequence"] == 0         # no inhibition
    assert K.stn_features(resp(np.zeros(400), 0.0125))["sequence"] == 0


def test_gpe_rule_needs_up_down_up_in_that_order():
    up_down_up = bump(12, 2, 0.1) - bump(25, 4, 0.028) + bump(50, 8, 0.05)
    f = K.gpe_features(resp(up_down_up, 0.03))
    assert f["sequence"] == 1 and (f["t_early"], f["t_inh"], f["t_late"]) == (12, 25, 50)
    assert f["early"] == pytest.approx(0.1, rel=0.02) and f["inh_depth"] == pytest.approx(0.028, rel=0.05)
    assert K.gpe_features(resp(bump(12, 2, 0.1) + bump(50, 8, 0.05), 0.03))["sequence"] == 0


def test_half_width_sees_the_middle_and_not_the_tails():
    s = np.linspace(-0.5, 0.5, 300)
    bump = np.exp(-0.5 * (s / 0.05) ** 2)
    w = K.half_width(bump, s)
    assert w == pytest.approx(2 * np.sqrt(2 * np.log(2)) * np.hypot(0.05, 0.01), abs=0.004)
    assert K.half_width(3 * bump, s) == w                               # height doesn't matter
    assert K.half_width(bump + 0.1 * (np.abs(s) > 0.3), s) == w         # nor do far tails
    assert K.half_width(np.exp(-0.5 * (s / 0.1) ** 2), s) > 1.8 * w
    assert np.isnan(K.half_width(np.zeros(300), s))


def test_bump_needs_to_clear_the_noise():
    assert K.bump_z(1.0, (1.0, 0.5), 1.0, 190) == 0
    assert K.bump_z(1.1, (1.0, 1.0), 1.0, 190) < 1                      # noise alone moves an L by a tenth
    assert K.bump_z(2.0, (1.0, 1.1), 1.0, 190) > 3
    assert K.bump_z(1.0, (2.0, 0.5), 1.0, 190) < -3


def test_flat_noise_is_no_inhibition():
    r = resp(np.random.default_rng(1).normal(0, 0.002, 400), 0.0125)
    assert abs(K.stretch_drop(r, 70, 170)) < 0.08                       # 100 bins; SD 0.02
    assert K.stretch_drop(resp(np.full(400, -0.005), 0.0125), 70, 90) == pytest.approx(0.1)
    assert np.isnan(K.stretch_drop(r, np.nan, np.nan))


def test_mode_count():
    r = np.random.default_rng(0)
    one = r.normal(30, 4, 5000)
    assert K.modes(one, 2.0) == 1
    assert K.modes(np.concatenate([one, r.normal(5, 2, 2000), r.normal(60, 4, 2000)]), 2.0) == 3


def test_modulation_is_a_squared_difference_over_the_printed_windows():
    s = np.linspace(-0.5, 0.5, 100)
    a, b = np.zeros((100, 900)), np.zeros((100, 900))
    b[np.abs(s - 0.05) <= 0.0225] = 0.1
    base, re = K.modulation(b, a, s, 0.1)
    assert (base, re) == (pytest.approx(1.9), pytest.approx(2.0))       # 0.01 x 190 ms and x 200 ms
    assert K.modulation(b, a, s, -0.3) == (0.0, 0.0)


@pytest.mark.parametrize("panel", ["tuning", "evoked", "blocks", "rates", "spatial", "two_site_panel"])
def test_every_panel_runs(panel):
    out = getattr(K, panel)(TINY, 5)
    assert out["features"]["kind"] == "table" and len(out["features"]["x"]) == len(out["features"]["y"]) > 0


def test_histogram_bins_count_from_the_test_pulse():
    """A stand-in network that fires cell 7 at known times around the last pulse of a pair."""
    class Fake:
        t_ms = 0.0
        C = {"stn": np.zeros(10), "gpe": np.zeros(10)}
        wiring = K.build_wiring("N", 3, np.random.default_rng(0))

        def run(self, ms, pulses=()):
            t0, self.t_ms = self.t_ms, self.t_ms + ms
            none = (np.zeros(0), np.zeros(0, dtype=int))
            if not pulses:
                return {"stn": none, "gpe": none}
            assert [t for t, _ in pulses] == [K.PRE_MS, K.PRE_MS + 35.0]
            test = t0 + pulses[-1][0]
            return {"stn": (test + np.array([-0.05, 0.0, 5.0, 5.95]), np.full(4, 7)), "gpe": none}

    h = K.psth(Fake(), K.two_site(0.1, 35.0), lead_ms=500, n_pulses=4, period_ms=1700)
    want = np.zeros((10, K.PRE_MS + K.POST_MS))
    want[7, K.PRE_MS - 1], want[7, K.PRE_MS], want[7, K.PRE_MS + 5] = 1, 1, 2
    np.testing.assert_allclose(h["stn"], want)
    assert not h["gpe"].any()
