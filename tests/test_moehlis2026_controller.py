"""The charge-balanced optimal stimulus on a made-up response curve: not a result."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from adapters.phase_response import PhaseResponse
from controllers.parkinsons.zimet2025 import optimal_stimulus
from controllers.parkinsons.moehlis2026 import optimal
from controllers.parkinsons.moehlis2026 import charge_balanced_stimulus, matched_without_charge_balance

PRC = PhaseResponse(9.0, 0.05, np.array([-0.12, 0.05, 0.0]), np.array([0.2, 0.03, -0.04]))
BETA = 1.3


@pytest.fixture(scope="module", params=[math.inf, 0.12])
def solved(request):
    return charge_balanced_stimulus(PRC, BETA, request.param)


def test_solves_the_boundary_value_problem(solved):
    s = solved
    assert s.theta[-1] == pytest.approx(2 * math.pi, abs=1e-8) and s.charge[-1] == pytest.approx(0.0, abs=1e-8)
    z, d, _ = PRC.evaluate(s.theta)
    np.testing.assert_allclose(s.u, np.clip((BETA * d - s.costate * z - s.charge_costate) / 2, -s.u_max, s.u_max), atol=1e-12)
    assert np.abs(s.u).max() <= s.u_max
    # nothing in the problem depends on time, so the Hamiltonian is constant
    h = s.u**2 - BETA * d * s.u + s.costate * (PRC.omega + z * s.u) + s.charge_costate * s.u
    assert np.ptp(h) < 1e-5 * max(1e-2, np.abs(h).max())
    assert s.energy == pytest.approx(np.trapezoid(s.u**2, s.times_ms), rel=1e-5)
    assert s.growth == pytest.approx(np.trapezoid(d * s.u, s.times_ms), rel=1e-5)
    assert np.trapezoid(s.u, s.times_ms) == pytest.approx(0.0, abs=1e-6)


def test_a_direct_optimizer_finds_nothing_cheaper(solved):
    """Every small change that keeps |u| <= u_max costs more once its two end misses are priced by the co-states."""
    t = solved.times_ms

    def run(u):
        def f(x, y):
            now, (z, d, _) = np.interp(x, t, u), PRC.evaluate(y[:1])[:, 0]
            return [PRC.omega + z * now, now, now * (now - BETA * d)]
        th, q, c = solve_ivp(f, (0, 9.0), [0.0, 0.0, 0.0], rtol=1e-8, atol=1e-10, max_step=0.05).y[:, -1]
        return c + solved.costate[-1] * (th - 2 * math.pi) + solved.charge_costate * q

    best = run(solved.u)
    assert best == pytest.approx(solved.cost, abs=1e-5)
    rng = np.random.default_rng(0)
    for _ in range(4):
        bump = sum(rng.normal() * np.sin(k * np.pi * t / 9.0) for k in range(1, 5))
        assert run(np.clip(solved.u + 0.02 * bump, -solved.u_max, solved.u_max)) > best - 1e-5


def test_the_extra_constraint_costs_something(solved):
    free = optimal_stimulus(PRC, BETA, solved.u_max)
    assert free.cost < solved.cost < 0.0
    assert abs(np.trapezoid(free.u, free.times_ms)) > 1e-3


def test_a_curve_that_needs_no_correction_gets_none():
    """Z = sin: by symmetry the optimum already carries no net charge, so both solvers must agree."""
    sine = PhaseResponse(2 * math.pi, 0.0, np.zeros(1), np.array([0.3]))
    a, b = charge_balanced_stimulus(sine, 2.0), optimal_stimulus(sine, 2.0)
    assert np.trapezoid(b.u, b.times_ms) == pytest.approx(0.0, abs=1e-6)
    assert a.charge_costate == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(a.u, b.u, atol=1e-6)


def test_matching_the_exponent(solved):
    m = matched_without_charge_balance(solved)
    assert m.lyapunov == pytest.approx(solved.lyapunov, abs=1e-9) and m.u_max == solved.u_max
    assert m.energy < solved.energy and m.beta < BETA


def test_matching_never_asks_far_from_the_answer(solved, monkeypatch):
    """At a large beta there may be no solution to find; the search must not need one."""
    def picky(prc, beta, *args, **kw):
        if not 0.6 * BETA < beta < 1.2 * BETA:
            raise RuntimeError("shooting found no solution")
        return optimal_stimulus(prc, beta, *args, **kw)
    monkeypatch.setattr(optimal, "optimal_stimulus", picky)
    assert matched_without_charge_balance(solved).lyapunov == pytest.approx(solved.lyapunov, abs=1e-9)


def test_converges_with_the_step():
    a, b = (charge_balanced_stimulus(PRC, BETA, 0.12, steps=n) for n in (2000, 8000))
    assert a.lyapunov == pytest.approx(b.lyapunov, rel=1e-5) and a.energy == pytest.approx(b.energy, rel=1e-5)


def test_refuses_nonsense():
    for beta, u_max in ((0.0, 1.0), (1.0, 0.0)):
        with pytest.raises(ValueError):
            charge_balanced_stimulus(PRC, beta, u_max)
