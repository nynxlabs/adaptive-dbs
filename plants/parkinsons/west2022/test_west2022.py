"""Unit tests and wiring checks. None of these numbers is a result about the paper."""
import math

import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.parkinsons.west2022 import CBGT, WestPlant, analysis, linear
from plants.parkinsons.west2022 import params as P

# Made-up test values: we found neither in the paper.
TEST = {"R": 0.6, "sigma": 0.01, "h_ms": 0.05}


def test_log_scaled_option_stays_close_to_the_posterior():
    """Also a check on our transcription of the table."""
    tables = {"tau": P.TAU_MS, "H": P.H_HZ, "C": P.C, "omega": P.OMEGA_HZ, "delay": P.DELAY_MS}
    for name, table in tables.items():
        for key, row in table.items():
            slack = {"tau": 0.5, "delay": 0.51}.get(name, 0.01 * abs(row.posterior))
            assert abs(P.value(name, key, row, "log_scaled") - row.posterior) <= slack, (name, key)


def test_structure_matches_the_equations():
    a = P.arrays()
    assert np.count_nonzero(a.local_hz) == 16 and np.count_nonzero(a.omega_hz) == 10
    assert (np.diag(a.local_hz)[[0, 1, 2, 3, 4, 8]] < 0).all() and (np.diag(a.local_hz)[5:8] == 0).all()
    assert (a.local_hz[[0, 1, 3], 2] < 0).all()                  # interneurons inhibit
    assert (a.omega_hz[:, [1, 2, 4]] <= 0).all() and (a.omega_hz[:, [0, 3, 5]] >= 0).all()
    assert P.arrays(scale=P.STATES["hd_up"]).omega_hz[3, 0] == pytest.approx(3.5 * 1055)
    with pytest.raises(ValueError):
        P.arrays(scale={(3, 1): 2})


def test_values_we_did_not_find_are_required():
    for cfg in ({}, {"R": 1.0}, {"sigma": 1.0}, {"R": None, "sigma": 1.0}):
        with pytest.raises(ValueError, match="didn't find"):
            WestPlant(cfg)


@pytest.mark.parametrize("sigmoid", ["printed", "centred"])
def test_rest_settles_on_the_fixed_point(sigmoid):
    m = CBGT(R=0.6, sigma=0.0, seed=0, h_ms=0.05, sigmoid=sigmoid)
    assert linear.unstable_roots(m) == 0
    assert m.run(4000)[-1] == pytest.approx(linear.fixed_point(m), abs=1e-6)


def test_small_noise_spectrum_matches_the_linear_theory():
    m = CBGT(R=0.8, sigma=1e-3, seed=1, h_ms=0.05)
    m.run(3000)
    f, p = analysis.welch(m.run(200_000), 1000.0)
    keep = (f >= 6) & (f <= 40)
    # smooth over 5 Hz: 200 segments leave about 7% scatter per bin
    ratio = (p / linear.psd(m, np.maximum(f, 0.5)))[keep]
    smooth = np.apply_along_axis(lambda r: np.convolve(r, np.ones(5) / 5, "valid"), 0, ratio)
    assert np.abs(smooth - 1).max() < 0.2


def test_step_size_converges():
    m = [CBGT(R=0.6, sigma=0.0, seed=0, h_ms=h) for h in (0.05, 0.025, 0.0125)]
    a, b, c = (x.run(60) for x in m)
    assert np.abs(b - c).max() < 0.7 * np.abs(a - b).max()


@pytest.mark.parametrize("sigmoid", ["printed", "centred"])
def test_half_ms_step_is_stable_and_close_to_a_finer_one(sigmoid):
    """Made-up slope and noise. The coarse step reads high: measured, M2 and STN beta power is 7-17%
    above a 0.05 ms step's. This holds it to 20%, and the output stays bounded."""
    power = []
    for h in (0.5, 0.05):
        m = CBGT(R=0.5, sigma=5.0, seed=2, h_ms=h, sigmoid=sigmoid)
        m.run(3000)
        x = m.run(120_000)
        assert np.abs(x).max() < 50
        power.append(analysis.band_power(*analysis.welch(x, 1000.0), analysis.BROAD_BETA_HZ))
    assert power[0][[3, 6]] == pytest.approx(power[1][[3, 6]], rel=0.20)      # M2 and STN


def test_noise_layers_and_the_stimulus_unit():
    on = {k: np.flatnonzero(CBGT(R=1, sigma=2.0, seed=0, noise=k).noise_sd[:4]).tolist()
          for k in ("table", "equations", "middle")}
    assert on == {"table": [0, 3], "equations": [1, 3], "middle": [0]}
    assert CBGT(R=1, sigma=2.0, seed=0).stim_sd == pytest.approx(2 * 0.9364)


def test_stimulus_enters_as_eq7_says():
    # one step from rest: the stimulus changes only x_sp, by gain * sin(phase)
    for scaling, gain in (("as_noise", math.sqrt(5e-5)), ("drift", 5e-5)):
        a, b = (CBGT(R=1, sigma=1.0, seed=3, h_ms=0.05, out_ms=0.05, stim_scaling=scaling) for _ in range(2))
        a.run(1)
        b.run(1, amplitude=0.25, phase_rad=math.pi / 2)
        want = np.zeros(9)
        want[1] = 0.25 * 0.9364 * gain / 0.002
        assert b.x - a.x == pytest.approx(want)


def test_plant_interface_and_same_noise():
    a, b = WestPlant(TEST, 5), WestPlant(TEST, 5)
    assert isinstance(a, Plant)
    a.reset(), b.reset()
    on = StimCommand(on=True, amplitude=1.0, phase_rad=0.3)
    # chunking the steps changes nothing, stimulated or not: the phase runs on between commands
    whole = a.step(0.05, on).observation.values["stn_v"]
    parts = [b.step(0.02, on), b.step(0.03, StimCommand())]
    assert np.concatenate([r.observation.values["stn_v"] for r in parts]) == pytest.approx(whole)
    assert parts[0].stim.delivering and len(parts[0].pulses) == 0
    # the noise stream doesn't depend on the stimulation
    c = WestPlant(TEST, 5)
    c.reset()
    c.step(0.05, StimCommand())
    assert c.model.rng.bit_generator.state == a.model.rng.bit_generator.state
    with pytest.raises(StimCommandError):
        a.step(0.01, StimCommand(pulse_width_ms=0.06))
    with pytest.raises(ValueError):
        a.step(0.0005, StimCommand())


def test_bursts_and_plv():
    env = np.zeros(1000)
    env[100:200] = 1      # 100 ms: kept (one 14 Hz cycle is 71 ms)
    env[500:540] = 1      # 40 ms: dropped
    assert analysis.bursts(env, 1000.0, P.BETA1_HZ) == [(100, 200)]
    ramp = np.linspace(0, 20, 500)
    assert analysis.plv(ramp + 1.0, ramp) == pytest.approx(1)


def test_spectrum_units_and_pooled_r2():
    t = np.arange(20_000) / 1000
    f, p = analysis.welch(np.sin(2 * np.pi * 18 * t)[:, None], 1000.0)
    assert f[p[:, 0].argmax()] == 18 and p.sum() == pytest.approx(0.5, rel=1e-3)
    y = [np.arange(5.0), np.arange(3.0)]
    assert analysis.pooled_r2(y, y) == 1
    assert analysis.pooled_r2([np.full(5, 2.0), np.full(3, 1.0)], y) == pytest.approx(0)


def test_phase_difference_sign():
    t = np.arange(2000) / 1000
    z = [np.exp(1j * (2 * np.pi * 18 * t + a)) for a in (math.radians(200), 0.0)]
    assert analysis.mean_angle_deg(*z, [(0, 500), (900, 1400)]) == pytest.approx(200)
