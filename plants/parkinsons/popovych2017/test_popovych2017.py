"""The two parameter sets of Popovych, Lysyansky & Tass 2017, and what they share with 2019."""
from dataclasses import replace

import pytest

from plants.parkinsons.popovych2017 import SYNCHRONIZED, WEAK
from plants.parkinsons.popovych2019 import GPE, STN, NetworkParams, PulseShape

# Table S1 of the 2017 supplement, typed from that supplement (STN, GPe); None where it has a dash.
TABLE_S1 = {
    "gL": (2.25, 0.1), "gK": (40, 30), "gNa": (50, 120), "gT": (0.5, 0.5), "gCa": (0.5, 0.15), "gAHP": (9, 30),
    "vL": (-60, -55), "vK": (-80, -80), "vNa": (55, 55), "vCa": (140, 120), "tau_h1": (500, 0.27),
    "tau_n1": (100, 0.27), "tau_r1": (17.5, None), "tau_h0": (1, 0.05), "tau_n0": (1, 0.05), "tau_r0": (40, None),
    "phi_h": (5, 0.1), "phi_n": (5, 0.3), "phi_r": (2, 1), "k1": (15, 30), "kCa": (22.5, 3), "alpha": (5, 2),
    "Iapp_mean": (10, -4.24), "Iapp_sd": (0.015, 0), "Cm": (1, 1), "theta_m": (-30, -37), "theta_h": (-39, -58),
    "theta_n": (-32, -50), "theta_r": (-67, -70), "theta_a": (-63, -57), "theta_b": (0.4, None),
    "theta_s": (-39, -35), "theta_h_tau": (-57, -40), "theta_n_tau": (-80, -40), "theta_r_tau": (68, None),
    "theta_gH": (-39, -57), "theta_g": (30, 20), "sigma_m": (15, 10), "sigma_h": (-3.1, -12), "sigma_n": (8, 14),
    "sigma_r": (-2, -2), "sigma_a": (7.8, 2), "sigma_b": (-0.1, None), "sigma_s": (8, 2), "sigma_h_tau": (-3, -12),
    "sigma_n_tau": (-26, -12), "sigma_r_tau": (-2.2, None), "sigma_gH": (8, 2), "beta": (1, 0.045),
    "tau_r": (None, 30), "eps_mean": (5e-5, 0.0055), "eps_sd": (0, 2e-5),
}


def test_table_s1_of_2017_is_the_shared_plants_table():
    for name, (stn, gpe) in TABLE_S1.items():
        assert (getattr(STN, name), getattr(GPE, name)) == (stn, gpe), name
    assert set(TABLE_S1) == set(vars(STN))


def test_only_the_coupling_and_the_period_differ_from_2019():
    for p, g, T in ((SYNCHRONIZED, 1.7, 110), (WEAK, 1.28, 100)):
        assert (p.g_gs, p.filter_period_ms, p.g_sg, p.v_sg, p.v_gs, p.n) == (g, T, 0.4, 0, -100, 200)
        assert (p.filter_alpha, p.filter_kf) == (0.008, 0.008)
        assert replace(p, g_gs=1.38, filter_period_ms=103.0) == NetworkParams()


def test_pulse_is_the_printed_one():
    s = PulseShape()
    assert (s.frequency_hz, s.pw_ms, s.ratio) == (130, 0.2, 10)
    assert s.max_balanced_gap_ms == pytest.approx(5.49, abs=0.005)
