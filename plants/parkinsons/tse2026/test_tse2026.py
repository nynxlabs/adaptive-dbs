"""Checks of the code on known answers and made-up values. The printed parameter sets are only run by the panels."""
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.parkinsons.tse2026 import (
    POPS, AddedInput, Cell, Population, RateModel, RateParams, Tse2026RatePlant, fixed_points, lif_locked_t_in,
    oscillation, random_start, spike_phases, time_to_spike,
)

QUIET = {(p, q): 0.0 for p in POPS for q in POPS}
TOY = RateParams(populations={p: Population(40.0, 0.05, 1.0, -5.0, 12.0) for p in POPS}, drive_proto=3.0, g_proto_stn=2.0,
                 weights={("STN", "Proto"): -1.5, ("Proto", "D2"): -3.0, ("FSI", "Proto"): -2.0, ("D2", "FSI"): -2.0})


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------- rate model


def test_uncoupled_rates_relax_to_the_sigmoid():
    p = replace(TOY, weights=QUIET, g_proto_stn=0.0)
    out = RateModel(p, (1.0, 2.0, 3.0, 4.0)).run(30.0)
    for k, name in enumerate(POPS):
        drive = 3.0 if name == "Proto" else -5.0
        end = 40.0 * sigmoid(0.05 * drive + 1.0)
        assert out[-1, k] == pytest.approx(end + (k + 1.0 - end) * math.exp(-30.0 / 12.0), abs=1e-8)


def test_the_delay_shifts_protos_input_to_the_stn():
    # Proto decays freely; the STN sees it through a nearly linear sigmoid, so its input can be checked
    b = 1e-7
    pops = dict(TOY.populations) | {"STN": Population(1 / b, b, 0.0, 0.0, 10.0), "Proto": Population(0.0, 0.0, 0.0, 0.0, 10.0)}
    p = RateParams(delay_ms=5.0, g_proto_stn=0.0, populations=pops, weights={("STN", "Proto"): -1.0})
    out = RateModel(p, (0.5 / b, 8.0, 0.0, 0.0)).run(25.0)[:, 0] - 0.5 / b
    # tau y' = -y - x(t - 5) / 4, with x = 8 before t = 0 and 8 exp(-t/10) after
    y5 = -2.0 * (1.0 - math.exp(-0.5))
    s = 20.0
    want = y5 * math.exp(-s / 10.0) - 2.0 * (s / 10.0) * math.exp(-s / 10.0)
    assert out[49] == pytest.approx(y5, abs=1e-5)
    assert out[-1] == pytest.approx(want, abs=1e-5)


@pytest.mark.parametrize("delay", [0.0, 7.0])
def test_fourth_order_convergence(delay):
    p, start = replace(TOY, delay_ms=delay), (10.0, 20.0, 5.0, 1.0)
    end = {dt: RateModel(p, start, dt).run(56.0)[-1] for dt in (1.0, 0.5, 0.05)}
    coarse, fine = (np.abs(end[dt] - end[0.05]).max() for dt in (1.0, 0.5))
    assert fine < 1e-4 and coarse / fine > 8.0


def test_split_runs_match_one_run_and_the_switch_waits():
    p = replace(TOY, delay_ms=4.0, stn_on_ms=30.0)
    one, two = RateModel(p), RateModel(p)
    whole = one.run(200.0)
    parts = np.vstack([two.run(x) for x in (0.1, 29.9, 170.0)])
    np.testing.assert_array_equal(whole, parts)
    off = RateModel(replace(p, g_proto_stn=0.0)).run(200.0)
    np.testing.assert_array_equal(whole[:300], off[:300])
    assert abs(whole[310, 1] - off[310, 1]) > 1e-6
    with pytest.raises(ValueError):
        RateModel(replace(p, delay_ms=0.05))


def test_forgetting_the_past_changes_nothing():
    p = replace(TOY, delay_ms=6.0, stn_on_ms=40.0)
    keep, drop, parts = RateModel(p), RateModel(p), []
    for _ in range(100):
        parts.append(drop.run(2.0))
        drop.forget()
    np.testing.assert_array_equal(np.vstack(parts), keep.run(200.0))
    assert drop.t_ms == pytest.approx(200.0) and len(drop.rates) == 61


def test_tables_hold_unless_replaced():
    a = RateModel(replace(TOY, drive_proto=None, g_proto_stn=None, weights=dict(TOY.weights) | {("Proto", "STN"): 1.2})).run(20.0)
    b = RateModel(replace(TOY, drive_proto=-5.0, g_proto_stn=1.2)).run(20.0)
    np.testing.assert_array_equal(a, b)


def test_oscillation_measures_a_known_wave():
    t = np.arange(20000) * 0.1
    x = np.zeros((len(t), 4))
    x[:, 1] = 50.0 + 12.0 * np.cos(2 * np.pi * 0.02 * t)
    x[:, 0] = 15.0 + 3.0 * np.cos(2 * np.pi * 0.02 * t + math.radians(110.0))
    m = oscillation(x, 0.1)
    assert m["amplitude"] == pytest.approx(24.0) and m["hz"] == pytest.approx(20.0)
    assert m["phase"] == pytest.approx(110.0)


# ---------------------------------------------------------------- single cells


def test_lif_time_to_spike_matches_the_closed_form():
    c = Cell("LIF", 1.5, 0.3, 3.0, 0.0)
    for t_in in (1.0, 1.4, 2.0):        # spike with inhibition off; the next one falls in the following off epoch
        v = 1.5 - 1.5 * math.exp(-(t_in - 0.75))
        first = 0.0 - math.log(0.5 / 1.5)
        if first <= t_in - 0.75:
            want = first
        else:
            w = 1.2 + (v - 1.2) * math.exp(-1.5)
            inside = t_in - 0.75 + math.log((v - 1.2) / (1.0 - 1.2)) if v < 1.0 else 0.0
            want = inside if inside <= t_in + 0.75 else t_in + 0.75 + math.log((w - 1.5) / (1.0 - 1.5))
        assert time_to_spike(c, t_in)[0] == pytest.approx(want, abs=1e-7)


def test_qif_time_to_spike_without_inhibition():
    c, s = Cell("QIF", 0.8, 0.0, 6.0, -0.4), math.sqrt(0.8)
    want = (math.atan(1.0 / s) + math.atan(0.4 / s)) / s
    np.testing.assert_allclose(time_to_spike(c, [-1.4, 0.0, 2.0, 4.0]), want, atol=1e-8)


def test_eif_time_to_spike_is_the_integral_of_one_over_dv():
    c = Cell("EIF", 0.3, 0.0, 6.0, -0.1, slope=0.2, v_t=0.1)
    v = np.linspace(-0.1, 1.0, 200001)
    y = 1.0 / (0.3 - v + 0.2 * np.exp((v - 0.1) / 0.2))
    np.testing.assert_allclose(time_to_spike(c, [0.0, 3.0]), np.trapezoid(y, v), atol=1e-6)


def test_a_cell_held_below_threshold_never_spikes():
    assert np.isnan(time_to_spike(Cell("LIF", 0.9, 0.1, 2.0, 0.0), 0.0)[0])


def test_lif_fixed_points_match_the_supplements_formula():
    c = Cell("LIF", 1.45, 0.5, 1.8, 0.0)
    want = 360.0 * lif_locked_t_in(c) / 1.8
    assert 90.0 < want < 270.0
    stable = [p for p, ok in fixed_points(c) if ok]
    assert stable == [pytest.approx(want, abs=1e-3)]
    assert all(p < 90.0 or p > 270.0 for p, ok in fixed_points(c) if not ok)
    assert spike_phases(c, 60)[-1] == pytest.approx(want, abs=1e-3)      # the map converges to it


@pytest.mark.parametrize("t_in", [-0.4, 0.3, 1.2])
def test_sine_time_to_spike_matches_scipy(t_in):
    c, w = Cell("QIF", 0.9, 0.15, 2.4, -0.3), 2.0 * math.pi / 2.4
    crosses = lambda t, v: v[0] - 1.0  # noqa: E731
    crosses.terminal = True
    # the printed input, a (sin(2 pi t/T + pi/2) + 1), with its peak moved to t_in
    sol = solve_ivp(lambda t, v: 0.9 + v**2 - 0.15 * (math.sin(w * (t - t_in) + math.pi / 2) + 1.0), (0.0, 9.0), [-0.3],
                    events=crosses, rtol=1e-11, atol=1e-12)
    assert time_to_spike(c, t_in, "sine")[0] == pytest.approx(sol.t_events[0][0], abs=1e-7)


def test_unknown_shape_is_refused():
    with pytest.raises(ValueError):
        time_to_spike(Cell("LIF", 2.0, 0.4, 2.0, 0.0), 0.0, "triangle")


def test_step_size_doesnt_matter():
    for c in (Cell("QIF", 0.7, 0.3, 2.2, -0.1), Cell("EIF", 0.2, 0.15, 2.5, 0.0, slope=0.2, v_t=0.1)):
        for shape in ("square", "sine"):
            x = np.linspace(-0.5, 1.5, 9)
            np.testing.assert_allclose(time_to_spike(c, x, shape), time_to_spike(c, x, shape, steps=1600), atol=1e-6)


# ---------------------------------------------------------------- plant interface


def test_plant_steps_and_reports():
    plant = Tse2026RatePlant(AddedInput("STN", 50.0), TOY, seed=3)
    assert isinstance(plant, Plant)
    a = plant.step(0.05, StimCommand(on=False)).observation
    assert (a.t_start_s, a.t_end_s) == (0.0, 0.05) and len(a.values["proto_rate"]) == 50
    whole = RateModel(TOY, random_start(3)).run(50.0)
    np.testing.assert_array_equal(a.values["stn_rate"], whole[9::10, 0])


def test_added_input_reaches_only_its_target_and_stops_when_off():
    p = replace(TOY, weights=QUIET, g_proto_stn=0.0)
    on, off = (Tse2026RatePlant(AddedInput("FSI", 50.0), p, seed=1) for _ in range(2))
    x = on.step(0.02, StimCommand(amplitude=20.0, on=True)).observation.values
    y = off.step(0.02, StimCommand(amplitude=20.0, on=False)).observation.values
    assert x["fsi_rate"][-1] > y["fsi_rate"][-1] + 1.0
    for s in ("stn_rate", "proto_rate", "d2_rate"):
        np.testing.assert_array_equal(x[s], y[s])
    with pytest.raises(StimCommandError):
        on.step(0.02, StimCommand(amplitude=51.0))
    with pytest.raises(StimCommandError):
        on.step(0.02, StimCommand(frequency_hz=130.0))
    with pytest.raises(ValueError):
        AddedInput("GPi", 1.0)
