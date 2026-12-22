"""Gating, rate and kernel functions against values computed by hand from the manuscript's
formulas (Tables 2-6, §2.1-2.3). Reference numbers were worked out with a calculator from the
printed equations, not from this package."""
import math

import numpy as np
import pytest

from plants.parkinsons.kumaravelu2016 import pallidum, stn, striatum, synapses, thalamus

approx = lambda x: pytest.approx(x, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("fn, v, want", [
    # Table 5 (STN): half-activation points give 0.5; time constants at chosen voltages
    (stn.m_inf, -40.0, 0.5), (stn.h_inf, -45.5, 0.5), (stn.n_inf, -41.0, 0.5),
    (stn.a_inf, -45.0, 0.5), (stn.b_inf, -90.0, 0.5), (stn.p_inf, -56.0, 0.5),
    (stn.q_inf, -85.0, 0.5), (stn.c_inf, -30.6, 0.5), (stn.d1_inf, -60.0, 0.5),
    (stn.tau_m, -53.0, 1.7), (stn.tau_h, -50.0, 12.25), (stn.tau_h, -60.0, 10.2869294326745),
    (stn.tau_n, -40.0, 5.5), (stn.tau_a, -40.0, 1.5), (stn.tau_b, -50.0, 48.61573673840806),
    (stn.tau_q, -50.0, 200.0), (stn.tau_p, -27.0, 5.327791359194986),
    (stn.tau_c, -27.0, 53.22493497287926), (stn.tau_d1, -30.0, 539.0257786231291),
    # Table 3 (GPe; Table 4 GPi identical)
    (pallidum.m_inf, -37.0, 0.5), (pallidum.m_inf, -30.0, 0.6681877721681662),
    (pallidum.h_inf, -58.0, 0.5), (pallidum.n_inf, -50.0, 0.5), (pallidum.a_inf, -57.0, 0.5),
    (pallidum.r_inf, -70.0, 0.5), (pallidum.s_inf, -35.0, 0.5),
    (pallidum.tau_h, -40.0, 0.185), (pallidum.tau_n, -52.0, 0.2473858162301013),
    # Table 2 (TH)
    (thalamus.m_inf, -37.0, 0.5), (thalamus.h_inf, -41.0, 0.5), (thalamus.p_inf, -60.0, 0.5),
    (thalamus.r_inf, -84.0, 0.5), (thalamus.a_h, -46.0, 0.128),
    (thalamus.tau_h, -46.0, 5.959219601416558), (thalamus.tau_r, -25.0, 4.35),
    # Table 6 (MSN), including the removable 0/0 points
    (striatum.alpha_m, -50.0, 2.024930184792738), (striatum.alpha_m, -54.0, 1.28),
    (striatum.beta_m, -20.0, 0.6415292030865769), (striatum.beta_m, -27.0, 1.4),
    (striatum.alpha_h, -50.0, 0.128), (striatum.beta_h, -27.0, 2.0),
    (striatum.alpha_n, -40.0, 0.4223112084849313), (striatum.alpha_n, -52.0, 0.16),
    (striatum.beta_n, -57.0, 0.5),
    (striatum.alpha_p, -21.0, 0.004568906927109301), (striatum.alpha_p, -30.0, 3.209e-4 * 9),
    (striatum.beta_p, -21.0, 0.0016808069271093016), (striatum.beta_p, -30.0, 3.209e-4 * 9),
    (striatum.g_gaba, 0.0, 2.0),
])
def test_gate_values(fn, v, want):
    assert float(fn(np.array(v))) == approx(want)


def test_stn_calcium_gates_and_eca():
    # ICaK and d2 gates (Table 5): both readings put their half-point where the printed constants say
    assert float(stn.r_inf(np.array(-0.17), None, "voltage")) == approx(0.5)
    assert float(stn.d2_inf(np.array(-0.1), None, "voltage")) == approx(0.5)
    assert float(stn.r_inf(None, np.array(0.17), "calcium")) == approx(0.5)
    assert float(stn.d2_inf(None, np.array(0.1), "calcium")) == approx(0.5)
    # calcium reading: r activates and d2 inactivates as [Ca]i rises
    assert stn.r_inf(None, np.array(0.3), "calcium") > 0.5 > stn.r_inf(None, np.array(0.05), "calcium")
    assert stn.d2_inf(None, np.array(0.3), "calcium") < 0.5 < stn.d2_inf(None, np.array(0.05), "calcium")
    # Table 5: ECa with the natural log (our reading)
    assert float(stn.e_ca(np.array(0.005))) == approx(165.62598256699712)


def test_th_potassium_uses_h():
    # IK (Table 2): gK (0.75 (1 - h))^4 (v - EK); at h = 0.2, v = 0: 5 * 0.1296 * 75
    st = {"v": np.array([0.0]), "h": np.array([0.2]), "r": np.array([0.0])}
    assert float(thalamus.currents(st)["k"][0]) == approx(5 * 0.12960000000000008 * 75)


def test_synaptic_kernels():
    # the alpha kernel (§2.1) peaks at t = tau with gbar/e
    assert float(synapses.alpha_kernel(np.array(5.0), 0.43, 5.0)) == approx(0.43 / math.e)
    assert float(synapses.alpha_kernel(np.array(-1.0), 0.43, 5.0)) == 0.0
    # the bi-exponential kernel (§2.3): f normalises the peak to gbar (f by hand for 0.4 / 7.7 ms)
    assert synapses.biexp_peak_factor(0.4, 7.7) == approx(1.2403596542265043)
    t = np.linspace(0, 20, 200001)
    for tr, td in ((0.4, 7.7), (0.5, 2.49), (2.0, 90.0), (2.0, 67.0)):
        assert synapses.biexp_kernel(t, 0.3, tr, td).max() == pytest.approx(0.3, rel=1e-5)


@pytest.mark.parametrize("kind, spec", [
    ("alpha", {"tau": 5.0, "gbar": 0.43, "td": 1.0}),
    ("biexp", {"tau_r": 0.5, "tau_d": 2.49, "gbar": 0.43, "td": 1.0}),
])
def test_kernel_propagation_matches_formula(kind, spec):
    """The exact-propagation state equations reproduce the closed-form kernel (sum of two spikes)."""
    dt = 0.01
    ks = synapses.KernelSet(kind, [spec], 1, 1, dt, "sum")
    n = 3000
    arrivals = np.zeros(n, bool)
    arrivals[[100, 400]] = True
    got = np.zeros(n)
    for i in range(n):
        ks.advance(np.array([[arrivals[i]]]))
        got[i] = ks.value()[0, 0]
    t = np.arange(n) * dt
    fn = (lambda x: synapses.alpha_kernel(x, 0.43, 5.0)) if kind == "alpha" else \
        (lambda x: synapses.biexp_kernel(x, 0.43, 0.5, 2.49))
    want = fn(t - t[100]) + fn(t - t[400])
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)
