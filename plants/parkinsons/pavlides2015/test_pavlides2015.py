"""Checks of the Pavlides 2015 plant against what the paper prints and against known solutions.

These check the code. None of them runs a printed parameter set to a steady state and looks at its
rates or frequency: that is what the pre-registered panels do (adapters/pavlides2015_panels.py).
"""
import math
from dataclasses import MISSING, fields

import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError, StimLimits, StimState
from plants.parkinsons.pavlides2015 import (
    CAPTION_A,
    CAPTION_C,
    DBSDrive,
    Params,
    PavlidesPlant,
    RateNetwork,
    block,
    feedback,
    resonance,
    sigmoid,
    simulate,
)
from plants.parkinsons.pavlides2015.params import FITTED
from plants.parkinsons.pavlides2015.stability import (
    dominant_frequency,
    reduced_boundary,
    reduced_simulate,
    threshold,
    unstable_roots,
)

# made up for these tests, from no source
TOY = Params(w_SG=1.0, w_GS=1.0, w_CS=1.0, w_SC=1.0, w_GG=0.5, w_CC=1.0, C=50.0, Str=5.0, T_CC=3.0,
             tau_E=15.0, tau_I=15.0, B_E=10.0, B_I=10.0, M_E=60.0, M_I=250.0)
OFF = TOY.with_(w_SG=0.0, w_GS=0.0, w_CS=0.0, w_SC=0.0, w_GG=0.0, w_CC=0.0)


def test_fitted_parameters_are_required():
    assert {f.name for f in fields(Params) if f.default is MISSING} == set(FITTED) == set(CAPTION_A) == set(CAPTION_C)
    with pytest.raises(TypeError):
        Params()


def test_printed_sets_were_copied_within_table_1():
    # Table 1; for the weights, Models, Fitting. Catches a slip in copying a value
    ranges = {"T_CC": (1, 10), "tau_E": (10, 20), "tau_I": (10, 20), "B_E": (0, 20), "B_I": (0, 20),
              "M_E": (50, 80), "M_I": (200, 330)}
    ranges |= {w: (0, 10) for w in FITTED if w.startswith("w_")}
    for printed in (CAPTION_A, CAPTION_C):
        assert all(lo <= printed[k] <= hi for k, (lo, hi) in ranges.items())


def test_which_printed_set_each_model_gets():
    # by default the resonance model has w_SC = 0, which is how the paper defines it
    assert resonance().w_SC == 0.0 and feedback().w_SC == 8.93
    assert resonance("by_panel") == feedback() and feedback("by_panel") == resonance()
    with pytest.raises(ValueError):
        resonance("other")


def test_shared_sigmoid_is_eq_2():
    x = np.linspace(-300, 600, 91)
    for M, B in ((300.0, 10.0), (400.0, 20.0)):
        eq2 = M / (1 + (M - B) / B * np.exp(-4 * x / M))
        np.testing.assert_allclose(sigmoid(x, M, B), eq2, rtol=1e-12)


def test_uncoupled_populations_relax_exponentially():
    # with every weight 0 each rate goes to F(constant input) with its own time constant
    t, x = simulate(OFF, 60.0, every=1)
    p = OFF
    targets = [sigmoid(0.0, p.M_S, p.B_S), sigmoid(-p.Str, p.M_G, p.B_G), sigmoid(p.C, p.M_E, p.B_E),
               sigmoid(0.0, p.M_I, p.B_I)]
    for i, (x_inf, tau) in enumerate(zip(targets, (p.tau_S, p.tau_G, p.tau_E, p.tau_I))):
        np.testing.assert_allclose(x[:, i, 0], x_inf * (1 - np.exp(-t / tau)), rtol=1e-9)


# (weight, source, target, delay, sign): Eq. 1
CONNECTIONS = [("w_CS", 2, 0, "T_CS", 1), ("w_GS", 1, 0, "T_GS", -1), ("w_SG", 0, 1, "T_SG", 1),
               ("w_GG", 1, 1, "T_GG", -1), ("w_SC", 0, 2, "T_SC", -1)]


@pytest.mark.parametrize("w,src,dst,delay,sign", CONNECTIONS)
def test_each_connection_has_its_source_target_delay_and_sign(w, src, dst, delay, sign):
    _, base = simulate(OFF, 60.0, every=1)
    t, x = simulate(OFF.with_(**{w: 2.0}), 60.0, every=1)
    diff = x[:, :, 0] - base[:, :, 0]
    d = getattr(OFF, delay)
    changed = np.abs(diff) > 1e-12
    assert not changed[:, [i for i in range(4) if i != dst]].any()
    assert not changed[t <= d + 1e-9, dst].any() and changed[t > d + 0.15, dst].all()
    assert (sign * diff[t > d + 0.15, dst] > 0).all()


def test_the_cortical_weight_drives_both_directions():
    # E' has -w_CC I, I' has +w_CC E, both after T_CC
    _, base = simulate(OFF, 10.0, every=1)
    t, x = simulate(OFF.with_(w_CC=2.0), 10.0, every=1)
    diff = x[:, :, 0] - base[:, :, 0]
    late = t > OFF.T_CC + 0.15
    assert (diff[late, 2] < 0).all() and (diff[late, 3] > 0).all()
    assert np.abs(diff[t <= OFF.T_CC + 1e-9]).max() < 1e-12


def test_first_delay_window_matches_the_exact_solution():
    # linear cortex, history 0, C = 1: E = 1 - e^(-t/tau) until T_CC; then I' has a known forcing
    p = OFF.with_(w_CC=2.0, C=1.0, Str=0.0, T_CC=4.65)  # a delay between two steps
    t, x = simulate(p, 9.0, every=1, linear=True)
    s = np.clip(t - p.T_CC, 0, None) / p.tau_I
    np.testing.assert_allclose(x[:, 3, 0], p.w_CC * (1 - np.exp(-s) - s * np.exp(-s)), atol=5e-5)


def test_step_size_converges():
    _, a = simulate(TOY, 200.0, every=10, dt=0.1)
    _, b = simulate(TOY, 200.0, every=20, dt=0.05)
    assert np.abs(a - b).max() < 0.02


def test_lanes_do_not_mix():
    other = TOY.with_(w_CC=2.0, T_CC=1.7)
    _, both = simulate([TOY, other], 50.0)
    np.testing.assert_array_equal(both[:, :, 0], simulate(TOY, 50.0)[1][:, :, 0])
    np.testing.assert_array_equal(both[:, :, 1], simulate(other, 50.0)[1][:, :, 0])


def test_delay_below_one_step_is_refused():
    with pytest.raises(ValueError):
        RateNetwork(TOY.with_(T_CC=0.05))


def test_blocks():
    assert block(TOY, "w_CS", mean_E=20.0) == TOY.with_(w_CS=0.0, C_adj=20.0)  # Models, Fitting
    assert block(TOY, "Str").Str == 0.0
    with pytest.raises(ValueError):
        block(TOY, "w_CS")
    with pytest.raises(ValueError):
        block(TOY, "w_CC")


# ---------------------------------------------------------------- stability


def test_threshold_of_the_cortical_loop_without_delay_difference():
    # two equal lags and a loop delay 2 T: threshold and frequency solve
    # 2 atan(w tau) + 2 w T = pi, w_CC = 1 + (w tau)^2 under the root of the squared gain
    p = TOY.with_(w_SG=0.0, w_GS=0.0, w_CS=1e-9, w_SC=0.0)
    lo, hi = 1e-6, math.pi / 2 / p.T_CC
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if math.atan(mid * p.tau_E) + mid * p.T_CC < math.pi / 2 else (lo, mid)
    expect = math.sqrt(1 + (lo * p.tau_E) ** 2)
    assert threshold(lambda w: p.with_(w_CC=w)) == pytest.approx(expect, abs=1e-3)
    assert dominant_frequency(p.with_(w_CC=expect * 1.001)) == pytest.approx(lo * 1000 / (2 * math.pi), rel=0.01)


def test_the_stn_does_not_see_a_cut_off_cortex():
    p = TOY.with_(w_CC=5.0, w_CS=0.0, w_SC=0.0)
    assert unstable_roots(p, stn=True) == 0 and unstable_roots(p, stn=False) == 2


def test_growth_in_time_agrees_with_the_roots():
    p = TOY.with_(w_SG=0.5, w_GS=0.5, w_CC=0.5, C=1.0, Str=0.0)
    make = lambda w: p.with_(w_CS=w, w_SC=w)  # noqa: E731
    w = threshold(make)
    for factor, grows in ((0.9, False), (1.1, True)):
        s = simulate(make(factor * w), 1500.0, linear=True)[1][:, 0, 0]
        assert (np.ptp(s[-300:]) > np.ptp(s[600:900])) == grows


def test_reduced_boundary_solves_eq_8_and_separates_growth_from_decay():
    # made-up weights
    tau, w_GS, w_SG = 16.0, 1.5, 2.0
    for T in (10.0, 40.0, 90.0):
        w_SS, f = reduced_boundary(T, w_GS * w_SG, tau)
        z = 2j * math.pi * f * tau / 1000
        assert abs(z * z + 2 * z + w_GS * w_SG + 1 + w_SS * (z + 1) * np.exp(-z * T / tau)) < 1e-6
        for factor, grows in ((0.93, False), (1.07, True)):
            _, s = reduced_simulate(T, factor * w_SS, w_GS, w_SG, tau, 1500.0)
            assert (np.ptp(s[-3000:]) > np.ptp(s[5000:8000])) == grows


# ---------------------------------------------------------------- the Plant interface

DBS = DBSDrive(gain=-10.0, limits=StimLimits(amplitude=(0.0, 5.0), amplitude_units="toy", on_off=True),
               initial=StimState(frequency_hz=125.0, amplitude=2.0, pulse_width_ms=0.1, on=False))


def test_dbs_settings_are_required():
    with pytest.raises(TypeError):
        PavlidesPlant(TOY)
    with pytest.raises(TypeError):
        DBSDrive()


def test_plant_steps_match_one_long_run_and_repeat():
    plant = PavlidesPlant(TOY, DBS, seed=3)
    assert isinstance(plant, Plant)
    parts = [plant.step(0.02, StimCommand()).observation.values["gpe_rate"] for _ in range(5)]
    np.testing.assert_array_equal(np.concatenate(parts), simulate(TOY, 100.0)[1][:, 1, 0])
    plant.reset()
    np.testing.assert_array_equal(plant.step(0.02, StimCommand()).observation.values["gpe_rate"], parts[0])


def test_plant_stimulation_and_refusals():
    plant = PavlidesPlant(TOY, DBS)
    off = plant.step(0.1, StimCommand())
    plant.reset()
    on = plant.step(0.1, StimCommand(on=True))
    assert len(off.pulses) == 0 and len(on.pulses) == 13  # every 8 ms in [0, 0.1) s
    assert DBS.drive(on.stim) == pytest.approx(-10.0 * 2.0 * 0.0125)
    assert (on.observation.values["stn_rate"] < off.observation.values["stn_rate"]).all()
    with pytest.raises(StimCommandError):
        plant.step(0.1, StimCommand(frequency_hz=60.0))
    with pytest.raises(ValueError):
        plant.step(0.0005, StimCommand())
