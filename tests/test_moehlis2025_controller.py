"""The inputs of Moehlis et al. 2025 against their own equations, and the event trigger. Settings here are made up."""
import numpy as np
import pytest

from adapters.fourier_prc import FourierPRC
from adapters.interface import Observation, SignalSpec
from controllers.parkinsons.moehlis2025 import EventTriggered, cycle_inputs, first, optimal, second

PRC = FourierPRC(np.array([0.1, -0.2, 0.05]), np.array([0.0, 0.3, 0.1]))
OMEGA, BETA = 1.3, 2.0


def test_optimal_meets_its_boundary_conditions_and_conserved_quantity():
    o = optimal(PRC, OMEGA, BETA)
    assert o.theta[0] == 0 and o.theta[-1] == pytest.approx(2 * np.pi, abs=1e-8)
    # Eq. 6 has no explicit time, so u^2 + omega lam stays constant along a solution of Eq. 7-9
    c = o.u**2 + OMEGA * o.lam
    assert np.ptp(c) < 1e-6 * max(1, np.abs(OMEGA * o.lam).max())
    assert np.allclose(o.u, (BETA * PRC(o.theta, 1) + o.lam * PRC(o.theta)) / 2, atol=1e-6)


def test_no_nearby_stimulus_does_better():
    """Perturb u*, restore theta(T) = 2 pi, and the cost (Eq. 5) goes up."""
    from scipy.optimize import brentq
    o = optimal(PRC, OMEGA, BETA, steps=2000)
    dt = o.t[1] - o.t[0]

    def run(u):
        th, g = 0.0, 0.0
        for k in range(0, len(u) - 1, 2):
            h, r = 2 * dt, []
            for v, e in ((u[k], 0.0), (u[k + 1], 0.5), (u[k + 1], 0.5), (u[k + 2], 1.0)):
                x = th + e * h * (r[-1][0] if r else 0.0)
                r.append((OMEGA + float(PRC(x)) * v, v * v - BETA * float(PRC(x, 1)) * v))
            th += h / 6 * (r[0][0] + 2 * r[1][0] + 2 * r[2][0] + r[3][0])
            g += h / 6 * (r[0][1] + 2 * r[1][1] + 2 * r[2][1] + r[3][1])
        return th, g

    end, best = run(o.u)
    assert end == pytest.approx(2 * np.pi, abs=1e-6) and best == pytest.approx(o.cost, rel=1e-4)
    fix = PRC(OMEGA * o.t)
    for k in (1, 2, 3):
        bump = o.u + 0.05 * np.sin(k * OMEGA * o.t)
        c = brentq(lambda s: run(bump + s * fix)[0] - 2 * np.pi, -1, 1, xtol=1e-9)
        assert run(bump + c * fix)[1] > best


def test_small_beta_all_three_agree():
    """At small beta u* is u1-tilde plus a term that only holds the phase; u2-tilde tends to u1-tilde."""
    t = np.linspace(0, 2 * np.pi / OMEGA, 501)
    a, b = first(PRC, OMEGA, 1e-3, t), second(PRC, OMEGA, 1e-3, t)
    assert np.abs(a - b).max() < 1e-2 * np.abs(a).max()
    o = optimal(PRC, OMEGA, 1e-3)
    assert np.abs(o.u - first(PRC, OMEGA, 1e-3, o.t)).max() < 1e-2 * np.abs(o.u).max()


def test_second_against_eq_15_written_out():
    sine = FourierPRC(np.zeros(2), np.array([0.0, 0.4]))
    t = np.linspace(0, 2 * np.pi / OMEGA, 101)
    s, c = np.sin(OMEGA * t), np.cos(OMEGA * t)
    want = BETA / 2 * 0.4 * c - BETA**2 / (8 * OMEGA) * (0.4 * c) ** 2 * 0.4 * s
    assert np.allclose(second(sine, OMEGA, BETA, t), want, atol=1e-12)


def test_rescaling_gives_equal_energy_and_negative_beta_runs():
    for beta in (BETA, -BETA):
        o, u = cycle_inputs(PRC, OMEGA, beta)
        for w in u.values():
            assert np.sum((w[1:] ** 2 + w[:-1] ** 2) / 2 * np.diff(o.t)) == pytest.approx(o.energy, rel=1e-9)
    _, raw = cycle_inputs(PRC, OMEGA, BETA, rescale=False)
    assert np.allclose(raw["u1"], BETA / 2 * PRC(OMEGA * np.linspace(0, 2 * np.pi / OMEGA, len(raw["u1"])), 1))


def _play(readings, rule="crossing"):
    c = EventTriggered(np.array([0.0, 3.0]), np.array([1.0, 4.0]), period_ms=1.0, rule=rule)
    c.reset(0)
    spec = {"mean_voltage": SignalSpec("mean_voltage", "mV", 1000.0)}
    return [c.act(Observation(0, 0, {"mean_voltage": np.array([v])}, spec)).amplitude for v in readings], c.triggers


def test_trigger_needs_an_upward_crossing_and_a_finished_input():
    lo, hi = -60.0, 0.0
    assert _play([hi, hi, lo, hi, hi, hi, hi]) == ([0, 0, 0, 1, 2, 3, 0], 1)     # starting above, or staying above, isn't a crossing
    assert _play([lo, hi, lo, hi, hi, hi]) == ([0, 1, 2, 3, 0, 0], 1)            # a crossing during an input is ignored
    assert _play([lo, hi, hi, lo, hi]) == ([0, 1, 2, 3, 1], 2)                   # one on the first free sample counts
    assert _play([hi, hi, hi, hi], rule="above") == ([1, 2, 3, 1], 2)
    with pytest.raises(ValueError):
        _play([lo], rule="nope")
