"""The optimal stimulus and its event trigger, on made-up response curves: not a result."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from adapters.interface import Observation, SignalNeed, SignalSpec
from adapters.phase_response import PhaseResponse
from controllers.parkinsons.zimet2025 import EventTriggeredStimulus, optimal_stimulus, staircase

PRC = PhaseResponse(9.0, 0.05, np.array([-0.12, 0.05, 0.0]), np.array([0.2, 0.03, -0.04]))
SPEC = SignalSpec("v", "mV", 20_000.0)


@pytest.mark.parametrize("u_max", [math.inf, 0.12])
def test_solves_the_boundary_value_problem(u_max):
    beta = 1.3
    s = optimal_stimulus(PRC, beta, u_max)
    assert s.theta[0] == 0.0 and s.theta[-1] == pytest.approx(2 * math.pi, abs=1e-9)
    z, d, _ = PRC.evaluate(s.theta)
    np.testing.assert_allclose(s.u, np.clip((beta * d - s.costate * z) / 2, -u_max, u_max), atol=1e-12)
    # the problem doesn't depend on time, so the Hamiltonian (Eq. 6) is constant
    h = s.u**2 - beta * d * s.u + s.costate * (PRC.omega + z * s.u)
    assert np.ptp(h) < 1e-5 * max(1e-2, np.abs(h).max())
    assert s.energy == pytest.approx(np.trapezoid(s.u**2, s.times_ms), rel=1e-5)
    assert s.growth == pytest.approx(np.trapezoid(d * s.u, s.times_ms), rel=1e-5)
    # theta under u, from an independent integrator
    end = solve_ivp(lambda t, x: PRC.omega + PRC.evaluate(x)[0] * np.interp(t, s.times_ms, s.u), (0, 9.0), [0.0],
                    rtol=1e-9, atol=1e-10, max_step=0.02).y[0, -1]
    assert end == pytest.approx(2 * math.pi, abs=1e-5)


def test_no_nearby_stimulus_is_cheaper():
    beta, u_max = 1.3, 0.12
    s = optimal_stimulus(PRC, beta, u_max)
    t = s.times_ms

    def cost(u):
        sol = solve_ivp(lambda x, y: [PRC.omega + PRC.evaluate(y[:1])[0, 0] * np.interp(x, t, u),
                                      np.interp(x, t, u) * (np.interp(x, t, u) - beta * PRC.evaluate(y[:1])[1, 0])],
                        (0, 9.0), [0.0, 0.0], rtol=1e-8, atol=1e-10, max_step=0.05)
        return sol.y[1, -1], sol.y[0, -1] - 2 * math.pi

    best, _ = cost(s.u)
    assert best == pytest.approx(s.cost, abs=1e-5)
    rng = np.random.default_rng(0)
    for _ in range(4):
        bump = sum(rng.normal() * np.sin(k * np.pi * t / 9.0) for k in range(1, 5))
        u = np.clip(s.u + 0.02 * bump, -u_max, u_max)
        # the endpoint miss is priced by the co-state there
        c, miss = cost(u)
        assert c + s.costate[-1] * miss > best - 1e-5


def test_limit_that_never_binds_changes_nothing():
    free = optimal_stimulus(PRC, 1.3)
    loose = optimal_stimulus(PRC, 1.3, 1.01 * np.abs(free.u).max())
    np.testing.assert_allclose(loose.u, free.u, atol=1e-9)
    tight = optimal_stimulus(PRC, 1.3, 0.5 * np.abs(free.u).max())
    assert np.abs(tight.u).max() == 0.5 * np.abs(free.u).max()
    assert free.cost < tight.cost < 0.0


def test_converges_with_the_step():
    a, b = (optimal_stimulus(PRC, 1.3, 0.12, steps=n) for n in (2000, 8000))
    assert a.lyapunov == pytest.approx(b.lyapunov, rel=1e-5)


def test_staircase_keeps_the_charge():
    u = np.sin(np.linspace(0, 5, 301)) + 0.2
    for hold in (0.05, 0.4, 0.37):
        s = staircase(u, 9.0, hold)
        assert len(s) == math.ceil(9.0 / hold - 1e-9)
        assert s.sum() * hold == pytest.approx(np.trapezoid(u, dx=9.0 / 300))
    np.testing.assert_allclose(staircase(np.full(11, 0.7), 1.0, 0.1), 0.7)


def test_staircase_stays_within_the_limit():
    """To the last bit, or a plant whose largest current is u_max refuses it."""
    s = optimal_stimulus(PRC, 1.3, 0.12)
    for hold in (0.05, 0.0499, 0.013):
        assert np.abs(staircase(s.u, s.duration_ms, hold)).max() <= 0.12


def obs(*v):
    return Observation(0.0, 1.0, {"v": np.array(v, dtype=float)}, {"v": SPEC})


def controller(trigger, amplitudes=(1.0, -2.0, 3.0)):
    return EventTriggeredStimulus(np.array(amplitudes), signal=SignalNeed("v", "mV"), threshold=-30.0,
                                  amplitude_units="uA/cm^2", control_period_s=5e-5, trigger=trigger)


@pytest.mark.parametrize("trigger, want", [
    # a start above threshold isn't a crossing; one during a cycle is ignored
    ("crossing", [0, 0, 0, 1, -2, 3, 4, 0, 1]),
    ("above", [0, 1, -2, 3, 1, -2, 3, 0, 1]),
])
def test_trigger(trigger, want):
    c = controller(trigger, (1.0, -2.0, 3.0, 4.0) if trigger == "crossing" else (1.0, -2.0, 3.0))
    trace = [(), (0,), (-40,), (0,), (-40,), (0,), (0,), (-40,), (-10,)]
    if trigger == "above":
        trace = [(), (0,), (0,), (0,), (0,), (0,), (0,), (-40,), (-10,)]
    got = [c.act(obs(*v)) for v in trace]
    assert [g.amplitude for g in got] == want
    assert [g.on for g in got] == [w != 0 for w in want]
    assert c.started == want.count(1)
    c.reset(0)
    assert c.started == 0 and c.act(obs(-40)).on is False


def test_crossing_between_two_periods_and_inside_one():
    c = controller("crossing")
    assert c.act(obs(-31, -40)).on is False
    assert c.act(obs(-29)).on is True
    c.reset(0)
    assert c.act(obs(-31, -29, -31)).on is True


def test_crossing_with_one_step_left_starts_the_next_cycle():
    c = controller("crossing")
    got = [c.act(obs(v)).amplitude for v in (-40, 0, -40, 0, -40, -40, -40)]
    assert got == [0, 1, -2, 1, -2, 3, 0] and c.started == 2


@pytest.mark.parametrize("length", [20.0, 20.2, 20.5, 20.97])
def test_a_rhythm_as_long_as_the_stimulus_triggers_every_time(length):
    """Crossings one stimulus length apart, wherever they fall between samples."""
    c = controller("crossing", np.ones(math.ceil(length)))
    crossings = 0.3 + length * np.arange(1, 31)
    for k in range(int(crossings[-1]) + 3):  # the sample at time k: above for 5 periods after each crossing
        since = k - crossings[crossings <= k]
        c.act(obs(0.0 if len(since) and since[-1] < 5 else -40.0))
    assert c.started == 30
