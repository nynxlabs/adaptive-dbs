"""Su et al. 2019 and Zhu et al. 2021: the controllers, the gain tuning and the scores.

The plants here are made up (the mock plant, and small linear models); nothing measured on them says
anything about either paper's results.
"""
import math

import numpy as np
import pytest

from adapters import Adapter, Observation, SignalNeed, SignalSpec, StimCommand
from adapters.scenarios import su2019 as S
from adapters.su2019_panels import su_car, su_constant, su_dynamic, zhu_rmse
from controllers.parkinsons.su2019 import FrequencyPI, car_tuning as car
from controllers.parkinsons.zhu2021.frequency import (
    ZHU_CENTERS,
    ZHU_ETA,
    ZHU_WIDTHS,
    PositionalPI,
    RBFNetwork,
    RBFSettings,
    RBFSupervisor,
)
from plants.mock.plant import MockConfig, MockPlant

BETA = SignalNeed("beta_power", "a.u.")
RBF = dict(centers=ZHU_CENTERS, widths=ZHU_WIDTHS, input_offset=120.0, input_scale=50.0,
           momentum="difference")


def drive(c, beta, duration_s, tick=0.001):
    """Open loop: feed `beta(t)`; returns [(t, command)]."""
    c.reset(0)
    out = []
    for n in range(round(duration_s / tick) + 1):
        t = n * tick
        obs = Observation(max(t - tick, 0), t, {BETA.name: np.array([beta(t)])},
                          {BETA.name: SignalSpec(BETA.name, BETA.units, 1 / tick)})
        out.append((t, c.act(obs)))
    return out


def toy(seed=0, **kw):
    return MockPlant(MockConfig(beta_off=222.5, max_suppression=0.9, lag_s=0.05, process_noise=0.0,
                                measurement_noise=0.0, drive_half=0.5, **kw), seed)


# ---------------------------------------------------------------- Su's PI


def test_su_pi_follows_eq_8_with_the_error_8_ms_back():
    ramp = lambda t: 130.0 + 100.0 * t  # noqa: E731
    cmds = drive(FrequencyPI(BETA, 110.0), ramp, 0.25)
    # 5 Hz for the first 200 ms; the update comes one tick after the closing pulse
    assert {c.frequency_hz for t, c in cmds if t < 0.2005} == {5.0}
    e = ramp(0.201) - 110.0
    assert cmds[201][1].frequency_hz == pytest.approx(5.0 + 0.80 * 0.8 + 0.05 * e)


def test_su_pi_is_clamped_and_does_not_wind_up():
    c = FrequencyPI(BETA, 110.0)
    hz = [x.frequency_hz for _, x in drive(c, lambda t: 1e4 if t < 1 else 100.0, 3.0)]
    assert max(hz) == 200.0
    # the error's fall costs kp * 9900, so the first update after it goes straight to the floor
    assert hz[1010] == 5.0
    assert min(hz) == 5.0


def test_off_before_the_start_then_on():
    cmds = drive(FrequencyPI(BETA, 110.0, start_s=0.05), lambda t: 200.0, 0.1)
    assert [c.on for t, c in cmds if t < 0.0495] == [False] * 50
    assert all(c.on for t, c in cmds if t > 0.0495)


def test_pulses_are_spaced_by_the_frequency_the_controller_set():
    c = FrequencyPI(BETA, 110.0)
    trace = Adapter(c, toy()).run(3.0, 0)
    times = trace.pulses().times_s
    # the frequency in force just after each pulse's tick sets the gap to the next pulse
    hz = np.array([r.command.frequency_hz for r in trace.records])
    for a, b in zip(times[:-1], times[1:]):
        assert b - a == pytest.approx(1 / hz[int(a / 0.001 + 1e-6) + 1], rel=1e-6)
    assert c.updates == pytest.approx(len(times), abs=2)


def test_su_pi_settles_a_made_up_plant_on_its_target():
    trace = Adapter(FrequencyPI(BETA, 110.0), toy()).run(10.0, 0)
    assert trace.signal("beta_power")[-1000:] == pytest.approx(110.0, abs=1.0)


def test_open_loop_is_the_same_controller_without_gains():
    cmds = drive(FrequencyPI(BETA, 110.0, kp=0, ki=0, f0_hz=115.0), lambda t: 300.0, 0.1)
    assert {c.frequency_hz for _, c in cmds} == {115.0}


@pytest.mark.parametrize("kw", [{"tick_s": 0.005}, {"tick_s": 0.003}, {"f0_hz": 1.0},
                                {"on_settings": StimCommand(frequency_hz=1.0)}])
def test_bad_settings_are_refused(kw):
    with pytest.raises(ValueError):
        FrequencyPI(BETA, 110.0, **kw)


# ---------------------------------------------------------------- Zhu's P, PI and network


def test_zhu_p_is_positional():
    hz = drive(PositionalPI(BETA, 120.0, kp=0.1), lambda t: 220.0, 0.5)[-1][1].frequency_hz
    assert hz == pytest.approx(0.1 * 100.0)


@pytest.mark.parametrize("unit, first", [("s", 0.2), ("ms", 200.0), ("updates", 1.0)])
def test_zhu_pi_integral_units(unit, first):
    c = PositionalPI(BETA, 120.0, kp=0.5, ki=0.01, integral_in=unit)
    hz = drive(c, lambda t: 140.0, 0.201)[-1][1].frequency_hz
    assert hz == pytest.approx(0.5 * 20 + 0.01 * 20 * first)
    c.reset(0)
    assert c.integral == 0.0


def test_zhu_pi_needs_the_integral_unit():
    with pytest.raises(ValueError, match="integral_in"):
        PositionalPI(BETA, 120.0, kp=0.5, ki=0.5)


def test_network_steps_are_the_gradient():
    net = RBFNetwork(RBFSettings(**RBF))
    net.reset(3)
    x, u, eps = 0.7, 4.0, 1e-6
    steps = net.steps(x, net.output(x) - u)
    for values, step in zip((net.w, net.b, net.c), steps):
        for j in range(len(values)):
            keep, side = values[j], []
            for s in (eps, -eps):
                values[j] = keep + s
                side.append(0.5 * (net.output(x) - u) ** 2)
            values[j] = keep
            assert step[j] == pytest.approx(-ZHU_ETA * (side[0] - side[1]) / (2 * eps), rel=1e-5, abs=1e-9)


def test_weights_start_in_0_1_and_depend_on_the_seed():
    net = RBFNetwork(RBFSettings(**RBF))
    net.reset(1)
    a = net.w.copy()
    net.reset(2)
    assert np.all((a >= 0) & (a <= 1)) and not np.allclose(a, net.w)
    net.reset(1)
    assert np.array_equal(a, net.w)


def test_supervisor_takes_over_from_p_on_a_made_up_plant():
    p = PositionalPI(BETA, 120.0, kp=0.1)
    s = RBFSupervisor(BETA, 120.0, kp=0.1, rbf=RBFSettings(**RBF))
    beta = {c: Adapter(c, toy()).run(10.0, 0).signal("beta_power")[-1000:].mean() for c in (p, s)}
    assert beta[p] - 120.0 > 20.0                 # P alone leaves an offset
    assert beta[s] == pytest.approx(120.0, abs=2.0)
    assert abs(s.last["u_p"]) < 0.3 and s.last["u_rbf"] > 20.0


@pytest.mark.parametrize("bad", [{"widths": (5.0,)}, {"input_scale": 0.0}, {"momentum": "x"}])
def test_bad_network_settings_are_refused(bad):
    with pytest.raises(ValueError):
        RBFSettings(**{**RBF, **bad})


# ---------------------------------------------------------------- Su's gain tuning

A, B = (-0.5, 0.1, -0.05), (-0.2, -0.1, 0.05, -0.02)


def simulate(a, b, u, noise=0.0, seed=0):
    rng, y = np.random.default_rng(seed), [0.0] * 3
    for k in range(3, len(u)):
        y.append(-sum(a[i] * y[k - 1 - i] for i in range(3)) + sum(b[i] * u[k - i] for i in range(4))
                 + noise * rng.standard_normal())
    return np.array(y)


def test_rls_recovers_a_known_model():
    u = np.random.default_rng(0).uniform(5, 200, 1000)
    y = simulate(A, B, u)
    a, b = car.fit_rls(y, u, 3, 3, p0=1e6)
    assert a == pytest.approx(A, abs=1e-4) and b == pytest.approx(B, abs=1e-4)
    assert car.predict_one_step(y, u, a, b) == pytest.approx(y[3:], abs=1e-2)
    assert car.predict_free_run(y, u, a, b) == pytest.approx(y[3:], abs=1e-2)


def test_rls_matches_least_squares_on_noisy_data():
    u = np.random.default_rng(1).uniform(5, 200, 400)
    y = simulate(A, B, u, noise=3.0)
    phi, target = car.regressors(y, u, 3, 3)
    ls = np.linalg.lstsq(phi, target, rcond=None)[0]
    assert np.concatenate(car.fit_rls(y, u, 3, 3, p0=1e8)) == pytest.approx(ls, abs=1e-3)


def test_aic_prefers_the_true_order_over_a_smaller_or_much_larger_one():
    u = np.random.default_rng(2).uniform(5, 200, 1000)
    y = simulate(A, (-0.2, -0.1, 0.05, -0.3), u, noise=2.0)

    def score(n):
        a, b = car.fit_rls(y, u, n, n, p0=1e8)
        return car.aic(car.rmse(y[n:], car.predict_one_step(y, u, a, b)), len(y) - n, n, n)

    assert score(3) < min(score(1), score(2), score(12))


@pytest.mark.parametrize("error, sign", [("beta_minus_reference", 1.0),
                                         ("reference_minus_beta", -1.0)])
def test_routh_agrees_with_the_closed_loop_poles_and_a_simulation(error, sign):
    """Eq. (11)-(14) against the roots of D(z), and the loop run step by step with its error's sign."""
    rng, seen = np.random.default_rng(5), set()
    for _ in range(300):
        a, b = rng.uniform(-0.6, 0.6, 3), rng.uniform(-1.0, 1.0, 4)
        kp, ki = rng.uniform(0, 1), rng.uniform(0.02, 0.5)
        radius = np.abs(np.roots(car.characteristic(a, b, kp, ki, error))).max()
        stable = car.routh_stable(a, b, kp, ki, error)
        assert stable == (radius < 1)
        if abs(radius - 1) < 0.1:
            continue
        seen.add(stable)
        y, u, e = [1.0] * 4, [0.0] * 4, [sign] * 4        # target 0: e = +-y
        for _ in range(400):
            # b0 makes y(k) depend on u(k): solve the step for both
            past = -sum(a[i] * y[-1 - i] for i in range(3)) + sum(b[i] * u[-i] for i in range(1, 4))
            u_k = (u[-1] - kp * e[-1] + (kp + ki) * sign * past) / (1 - (kp + ki) * sign * b[0])
            y.append(past + b[0] * u_k)
            u.append(u_k)
            e.append(sign * y[-1])
            if abs(y[-1]) > 1e6:
                break
        assert (abs(y[-1]) < 1e-3) == stable
    assert seen == {True, False}


def test_order_choice_scores_every_order_on_the_same_samples(monkeypatch):
    u = np.random.default_rng(2).uniform(5, 200, 300)
    y, seen = simulate(A, (-0.2, -0.1, 0.05, -0.3), u, noise=2.0), []
    score = car.aic
    monkeypatch.setattr(car, "aic", lambda e, n, na, nb: seen.append(n) or score(e, n, na, nb))
    na, nb = car.best_order(y, u, 6, p0=1e6)
    assert set(seen) == {294} and len(seen) == 36
    assert nb >= 3 and 1 <= na <= 6


# ---------------------------------------------------------------- targets, scores, panels


def test_targets():
    s = S.StepTargets(2.0, 7)
    assert s(0.0) == s(1.999) != s(2.0)
    assert all(110 <= v <= 220 for v in s.levels)
    assert s.levels[0] != pytest.approx(np.random.default_rng(7).uniform(110, 220))    # not the plant's stream
    x = [S.SineTarget(0.5)(t) for t in np.linspace(0, 2, 401)]
    assert (min(x), max(x)) == (pytest.approx(90), pytest.approx(200))


def test_scores_on_known_series():
    t = np.arange(1, 30001) / 1000
    beta = np.where(t < 2.66, 222.0, 110.0)
    assert S.response_time(t, beta, 110.0) == pytest.approx(0.66)
    assert math.isnan(S.response_time(t, beta, 50.0))
    assert S.window_mean(t, t) == pytest.approx(16.0, abs=1e-3)
    assert S.rmse_last(t, np.where(t > 26, 123.0, 0.0), 120.0) == pytest.approx(3.0)
    sine = S.SineTarget(0.3)
    assert S.tracking_correlation(t, [2 * sine(x) + 1 for x in t], sine) == pytest.approx(1.0)


def test_excitation_shape_and_range():
    u, y = S.excite(toy(), "beta_power", 0, 20)
    assert len(u) == len(y) == 20 and u.min() >= 5 and u.max() <= 200
    weak = S.excite(toy(), "beta_power", 0, 20, StimCommand(amplitude=0.1))[1]
    assert weak.mean() > y.mean() + 1                     # the pulse setting reaches the plant
    assert np.corrcoef(u, y)[0, 1] < -0.5                 # the toy plant: more frequency, less beta


MOCK = {"factory": "plants.mock.plant:MockPlant", "signal": "beta_power", "settings_class": "MockConfig"}
PLANTS = {"pd": MOCK | {"settings": {"beta_off": 222.5}}, "healthy": MOCK | {"settings": {"beta_off": 162.0}}}


def test_panels_refuse_to_run_without_a_plant():
    with pytest.raises(RuntimeError, match="waits for the paper's circuit"):
        su_car({"plants": None}, 0)


def test_panel_entries_give_every_number(monkeypatch):
    monkeypatch.setattr(S, "END_S", 5.0)
    one = {"plants": PLANTS, "runs": 1}

    def keys(out):
        f = out["features"]
        assert len(f["x"]) == len(f["y"])
        return set(f["x"])

    k = keys(su_constant({**one, "targets": [110], "open_loop_target": 110, "open_loop_hz": [115]}, 0))
    assert {"healthy.beta", "pd.beta", "cl110.hz", "cl110.response_s", "ol115.beta"} <= k
    assert keys(su_dynamic({**one, "holds_s": [1.0], "sines_hz": [0.3]}, 0)) == {"step1.r", "sine0.3.r"}
    k = keys(su_car({**one, "samples": 60, "test_samples": 20, "p0": 1e6, "max_order": 3}, 0))
    assert {"order.na", "train.rmse", "test2.r", "b3", "stable.beta_minus_reference"} <= k
    k = keys(zhu_rmse({**one, "target": 120.0, "start_s": 1.0, "duration_s": 5.5, "integral_in": "s",
                       "pulse": {}, "rbf": {**RBF, "centers": [-1.0, 1.0], "widths": [5.0, 5.0]}}, 0))
    assert k == {"healthy.beta", "open130.rmse", "p.rmse", "pi.rmse", "rbf.rmse"}
