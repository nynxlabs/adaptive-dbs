"""Checks of the arithmetic, not of the paper's results."""
import numpy as np
import pytest
from numpy.polynomial import polynomial as P
from scipy.signal import lfilter

from plants.parkinsons.holt2014 import HEALTHY, PD, ClosedLoop, build_loop
from plants.parkinsons.holt2014.loop import path_tf, term_tf
from plants.parkinsons.holt2014.panel import meanfield_loop

IMPULSE = np.eye(1, 200)[0]
TERMS = [t for s in (PD, HEALTHY) for t in (*s.stn, *s.gpe)]


def damped_wave(term, n):
    k = n - term.delay
    wave = np.cos if term.kind == "cos" else np.sin
    return np.where(k >= 0, term.amplitude * term.gamma ** np.maximum(k, 0) * wave(term.omega * k), 0.0)


@pytest.mark.parametrize("term", TERMS)
def test_transform_is_the_damped_wave(term):
    np.testing.assert_allclose(lfilter(*term_tf(term), IMPULSE), damped_wave(term, np.arange(200)), atol=1e-12)


def test_path_is_the_sum_of_its_waves():
    want = sum(damped_wave(t, np.arange(200) - 2) for t in PD.gpe)
    np.testing.assert_allclose(lfilter(*path_tf(PD.gpe, extra_delay=2), IMPULSE), want, atol=1e-10)


def test_loop_matches_direct_evaluation_and_recursion():
    loop = build_loop(PD, gpe_gain=1.2)
    hz = np.array([5.0, 20.0, 34.0, 70.0])
    n = np.arange(3000)
    stn, gpe = (np.array([(sum(damped_wave(t, n) for t in terms) * np.exp(-2j * np.pi * f / 1000.0) ** n).sum() for f in hz])
                for terms in (PD.stn, PD.gpe))
    # near resonance the expanded denominator is ~1e-8 of its coefficients, so float64 keeps ~8 digits
    np.testing.assert_allclose(loop.response(hz), stn / (1 + 1.2 * gpe * stn), rtol=1e-6)
    # y = STN * (u - GPe * y), stepped sample by sample
    k = np.arange(60)
    hs, hg = (sum(damped_wave(t, k) for t in terms) for terms in (PD.stn, PD.gpe))
    u, y, e = np.zeros(60), np.zeros(60), np.zeros(60)
    u[0] = 1.0
    for i in range(60):
        e[i] = u[i] - 1.2 * sum(hg[j] * y[i - j] for j in range(1, i + 1))
        y[i] = hs[: i + 1] @ e[i::-1]
    np.testing.assert_allclose(loop.respond(u), y, atol=1e-10)


def test_resonance_and_poles_on_a_known_resonator():
    r, w = 0.99, 2 * np.pi * 0.034
    one = ClosedLoop(np.array([1.0]), np.array([1.0, -2 * r * np.cos(w), r**2]))
    assert one.dominant_pole() == pytest.approx((r, 34.0))
    assert one.resonance()[0] == pytest.approx(34.0, abs=0.1)
    assert np.isnan(ClosedLoop(np.array([1.0]), np.array([1.0])).resonance()).all()


def test_extra_delay_on_either_path_gives_the_same_poles():
    ns, ds = path_tf(PD.stn, extra_delay=3)
    ng, dg = path_tf(PD.gpe)
    want = P.polyadd(P.polymul(ds, dg), P.polymul(ns, ng))
    np.testing.assert_allclose(build_loop(PD, extra_delay=3).den, want, atol=1e-15)


def test_delay_on_both_paths_adds_up_in_the_loop():
    both, one = build_loop(PD, extra_delay=3, stn_extra_delay=3), build_loop(PD, extra_delay=6)
    np.testing.assert_allclose(both.den, one.den, atol=1e-15)
    np.testing.assert_allclose(both.num, np.concatenate((np.zeros(3), one.num)), atol=1e-15)


def test_panel_gives_the_numbers_on_our_page():
    table = meanfield_loop({"gain_factor": 1.1}, 0)["features"]
    f = dict(zip(table["x"], table["y"], strict=True))
    want = {"pd_peak_hz": 28.04, "healthy_peak_hz": 21.82, "pd_peak_mag": 0.463, "healthy_peak_mag": 0.508,
            "pd_max_pole_radius": 0.977, "healthy_max_pole_radius": 0.967, "pd_dominant_pole_hz": 38.70,
            "healthy_dominant_pole_hz": 22.89, "delay3_peak_hz": 37.62, "delay2_peak_hz": 37.78, "delay_mag_ratio": 1.052,
            "gain_mag_ratio": 0.986, "gain_shift_hz": 0.23}
    assert {k: f[k] for k in want} == pytest.approx(want, abs=0.006)


def test_panel_refuses_unknown_settings():
    with pytest.raises(ValueError, match="unknown settings"):
        meanfield_loop({"gain_factor": 1.1, "gain": 2.0}, 0)
