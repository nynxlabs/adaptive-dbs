"""Popovych et al. 2017 (PLOS ONE): the printed values, the four pulse shapes, the noise, the Plant
interface. Short checks of the code, not results."""
import numpy as np
import pytest

from adapters.interface import Plant, StimCommand
from plants.parkinsons.popovych2017pulsatile import (
    FINE, NUMERICS, STRONG, WEAK, FeedbackPlantConfig, NoisyNetwork, Popovych2017PulsatilePlant, stimulus_wave)
from plants.parkinsons.popovych2017pulsatile.controlled import FeedbackPulse
from plants.parkinsons.popovych2019 import GPE, STN, Network

# Table A of the 2017 paper's S1 Appendix, transcribed from it (not from the 2019 plant): STN, GPe.
TABLE_A = """
gL 2.25 0.1 | gK 40 30 | gNa 50 120 | gT 0.5 0.5 | gCa 0.5 0.15 | gAHP 9.0 30 | vL -60 -55 | vK -80 -80 | vNa 55 55
vCa 140 120 | tau_h1 500 0.27 | tau_n1 100 0.27 | tau_r1 17.5 - | tau_h0 1.0 0.05 | tau_n0 1.0 0.05 | tau_r0 40 -
phi_h 5 0.1 | phi_n 5 0.3 | phi_r 2 1.0 | k1 15 30 | kCa 22.5 3.0 | sigma_r_tau -2.2 - | alpha 5 2 | Cm 1 1
Iapp_mean 10 -4.24 | Iapp_sd 0.015 0 | theta_m -30 -37 | theta_h -39 -58 | theta_n -32 -50 | theta_r -67 -70
theta_a -63 -57 | theta_b 0.4 - | theta_s -39 -35 | theta_h_tau -57 -40 | theta_n_tau -80 -40 | theta_r_tau 68 -
theta_gH -39 -57 | theta_g 30 20 | sigma_m 15 10 | sigma_h -3.1 -12 | sigma_n 8 14 | sigma_r -2 -2 | sigma_a 7.8 2
sigma_b -0.1 - | sigma_s 8 2 | sigma_h_tau -3 -12 | sigma_n_tau -26 -12 | sigma_gH 8 2 | beta 1 0.045 | tau_r - 30
eps_mean 5e-5 0.0055 | eps_sd 0 2e-5
"""


def test_table_a_is_the_2019_plants_table():
    rows = [r.split() for line in TABLE_A.strip().splitlines() for r in line.split("|")]
    assert {r[0] for r in rows} == set(vars(STN))
    for name, *vals in rows:
        for cell, v in zip((STN, GPE), vals):
            assert getattr(cell, name) == (None if v == "-" else float(v)), name


def test_couplings_and_periods():
    assert (STRONG.g_gs, STRONG.filter_period_ms) == (1.7, 110) and (WEAK.g_gs, WEAK.filter_period_ms) == (1.28, 100)
    for p in (STRONG, WEAK):
        assert (p.n, p.g_sg, p.v_sg, p.v_gs, p.filter_alpha, p.filter_kf) == (200, 0.4, 0, -100, 0.008, 0.008)


@pytest.mark.parametrize("num,pw", [(NUMERICS, 0.5), (FINE, 0.2)])
def test_pulse_shapes(num, pw):
    m = num.steps_per_ms
    s = round(pw * m)
    w = {q: stimulus_wave(q, FeedbackPulse(pw_ms=pw), num) for q in "ABCD"}
    for v in w.values():
        assert v.size * 130 == 1000 * m and abs(v.sum()) < 1e-9
        assert (v[11 * s:] == 0).all() and (v[:11 * s] != 0).all()
    assert (w["A"][:s] == 1).all() and (w["A"][s:11 * s] == -0.1).all()         # anodic, short first
    assert (w["D"][:s] == -10).all() and (w["D"][s:11 * s] == 1).all()          # cathodic, short first
    assert np.array_equal(w["B"][:11 * s], np.roll(w["A"][:11 * s], 10 * s))    # the phases swapped
    assert np.array_equal(w["C"][:11 * s], np.roll(w["D"][:11 * s], 10 * s))
    assert np.abs(w["D"]).sum() == pytest.approx(10 * np.abs(w["A"]).sum())


def test_grid_and_waveform_errors():
    with pytest.raises(ValueError, match="whole number"):
        stimulus_wave("D", FeedbackPulse(pw_ms=0.5), FINE)
    with pytest.raises(ValueError):
        stimulus_wave("E", FeedbackPulse(), NUMERICS)
    with pytest.raises(ValueError, match="fit"):
        stimulus_wave("D", FeedbackPulse(pw_ms=1.0), NUMERICS)


def test_the_coarser_step_is_converged():
    # three type D pulses at K x(t) of a few hundredths, against a quarter of the step
    from plants.parkinsons.popovych2019 import Numerics

    out = []
    for m in (52, 104, 208):
        num = Numerics(steps_per_ms=m, record_every=m // 13)
        net = Network(STRONG, num, seed=0)
        net.advance(np.tile(stimulus_wave("D", FeedbackPulse(), num), 3), 0.4)
        out.append(net.y[[0, 6]].copy())
    coarse, fine = (np.abs(o - out[2]).max() for o in out[:2])
    assert coarse < 0.5 and fine < coarse / 6


def test_plant_interface_and_smooth_current():
    p = Popovych2017PulsatilePlant(FeedbackPlantConfig(waveform="smooth"), seed=1)
    assert isinstance(p, Plant)
    h = p.capabilities.min_step_s
    assert h == pytest.approx(4 / 13e3)
    r = p.step(5 * h, StimCommand(amplitude=-0.7, on=True))
    assert len(r.pulses) == 0 and len(r.observation.values["stn_lfp"]) == 20
    ref = Network(STRONG, NUMERICS, seed=1)
    ref.advance(np.ones(80), -0.7)
    assert np.array_equal(p.net.y, ref.y)
    p.step(100 * h, StimCommand())
    t, c = p.spikes()
    p.drop_spikes_before(10.0)
    assert len(t) and all(np.array_equal(u, v[t >= 10.0]) for u, v in zip(p.spikes(), (t, c)))
    q = Popovych2017PulsatilePlant(FeedbackPlantConfig(waveform="B"), seed=1)
    r = q.step(2 / 130, StimCommand(amplitude=0.3, on=True))
    assert len(r.pulses) == 2 and r.observation.t_end_s == pytest.approx(2 / 130)


def test_noise_has_the_right_size_and_reaches_every_cell():
    quiet = Network(STRONG, NUMERICS, seed=2)
    zero = NoisyNetwork(STRONG, NUMERICS, 2, 0.0)
    noisy = NoisyNetwork(STRONG, NUMERICS, 2, 0.06)
    wave = np.zeros(53)
    a, b = quiet.advance(wave), zero.advance(wave)
    noisy.advance(wave)
    np.testing.assert_allclose(zero.y, quiet.y, rtol=1e-12)
    for u, v in zip(a, b):
        np.testing.assert_allclose(u, v, rtol=1e-12)
    # one step: v's spread over the noise-free step is mu sqrt(dt)
    d = []
    for seed in range(20):
        n, q = NoisyNetwork(STRONG, NUMERICS, seed, 0.06), Network(STRONG, NUMERICS, seed)
        n.advance(np.zeros(1)), q.advance(np.zeros(1))
        d.append((n.y - q.y)[[0, 6]])
    d = np.array(d)
    assert d[:, 0].std() == pytest.approx(0.06 * np.sqrt(NUMERICS.dt), rel=0.06)
    assert d[:, 1].std() == pytest.approx(0.06 * np.sqrt(NUMERICS.dt), rel=0.06)
    p = Popovych2017PulsatilePlant(FeedbackPlantConfig(noise=0.06), seed=2)
    p.step(1 / 130, StimCommand())
    first = p.net.y.copy()
    p.reset()
    p.step(1 / 130, StimCommand())
    assert np.array_equal(p.net.y, first)             # the noise is seeded
