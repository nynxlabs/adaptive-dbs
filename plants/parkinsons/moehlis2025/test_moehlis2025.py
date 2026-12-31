"""Checks of the neuron, its response curve, the pairs and the population against their definitions. No paper results."""
import numpy as np
import pytest

from adapters.fourier_prc import FourierPRC
from adapters.interface import Plant, StimCommand, StimCommandError
from plants.parkinsons.moehlis2025 import Z_SIN, Z_SNIPER, CoupledNeurons, Neuron, limit_cycle, order_parameter, phase_difference
from plants.parkinsons.moehlis2025.neuron import rhs
from dataclasses import astuple

P = astuple(Neuron())
SEED = 900_000  # far from the seeds the panels use


def test_fourier_series_and_derivatives():
    th = np.linspace(0, 7, 40)
    assert np.allclose(Z_SIN(th), 0.5 * np.sin(th)) and np.allclose(Z_SIN(th, 1), 0.5 * np.cos(th))
    assert np.allclose(Z_SNIPER(th), 0.3 * (1 - np.cos(th))) and np.allclose(Z_SNIPER(th, 2), 0.3 * np.cos(th))
    g = 2 * np.pi * np.arange(64) / 64
    f = FourierPRC.from_samples(0.2 + np.sin(3 * g) - 0.4 * np.cos(5 * g), 10)
    assert np.allclose(f(th), 0.2 + np.sin(3 * th) - 0.4 * np.cos(5 * th))
    with pytest.raises(ValueError):
        FourierPRC.from_samples(np.zeros(20), 10)


def test_rates_are_finite_where_the_printed_formulas_divide_by_zero():
    for V in (-40.0, -55.0):
        here, near = rhs(V, 0.4, P), rhs(V + 1e-3, 0.4, P)
        assert np.isfinite(here).all() and np.allclose(here, near, rtol=1e-2, atol=1e-2)


def test_the_response_curve_predicts_a_small_kick():
    """Z is d theta / d V: kick V by a little at a phase, wait, and measure how much earlier the spikes come."""
    c = limit_cycle()
    T, dt = c.period_ms, 0.0025
    prc = c.prc()

    def late_spike(theta, dv):
        V, n = c.state(theta)
        V += dv
        steps, last = int(6.5 * T / dt), 0.0
        for k in range(steps):
            a = rhs(V, n, P)
            b = rhs(V + dt / 2 * a[0], n + dt / 2 * a[1], P)
            e = rhs(V + dt / 2 * b[0], n + dt / 2 * b[1], P)
            d = rhs(V + dt * e[0], n + dt * e[1], P)
            new = V + dt / 6 * (a[0] + 2 * b[0] + 2 * e[0] + d[0])
            if V < 0 <= new:
                last = dt * (k + V / (V - new))
            V, n = new, n + dt / 6 * (a[1] + 2 * b[1] + 2 * e[1] + d[1])
        return last

    for theta in (2.0, 4.0, 5.0):
        advance = (late_spike(theta, -0.02) - late_spike(theta, 0.02)) * c.omega / 0.04
        assert advance == pytest.approx(float(prc(theta)), abs=0.03 * np.abs(c.Z).max())


def test_both_phase_origins_give_the_same_curve_shifted():
    peak, cross = limit_cycle(), limit_cycle(phase_zero="-30")
    assert peak.period_ms == pytest.approx(cross.period_ms, rel=1e-6)
    assert peak.V[0] == pytest.approx(peak.V.max()) and cross.V[0] == pytest.approx(-30)
    assert peak.Z.max() == pytest.approx(cross.Z.max(), rel=1e-3)


def test_a_pair_without_stimulus_keeps_its_distance():
    phi = phase_difference(Z_SIN, 1.0, np.zeros(201), 2 * np.pi / 100, 0.01)
    assert len(phi) == 101 and np.allclose(phi, 0.01)


def test_plant_interface_seeds_and_refusals():
    a, b = CoupledNeurons(seed=SEED), CoupledNeurons(seed=SEED)
    assert isinstance(a, Plant)
    whole = a.step(2e-3, StimCommand(amplitude=1.0)).observation.values["mean_voltage"]
    parts = np.concatenate([b.step(d, StimCommand(amplitude=1.0)).observation.values["mean_voltage"] for d in (5e-4, 1e-3, 5e-4)])
    assert len(whole) == 200 and np.array_equal(whole, parts)
    a.reset(SEED + 1)
    assert not np.array_equal(a.step(2e-3, StimCommand(amplitude=1.0)).observation.values["mean_voltage"], whole)
    with pytest.raises(StimCommandError):
        a.step(1e-3, StimCommand(frequency_hz=130.0))
    with pytest.raises(ValueError):
        a.step(1.5e-5, StimCommand())


def test_without_noise_the_population_is_one_neuron():
    """Identical neurons feel no coupling: they stay identical and fire at the single neuron's period."""
    plant = CoupledNeurons({"D": 0.0, "n": 5}, seed=SEED)
    plant.step(0.06, StimCommand())
    assert np.ptp(plant.V) == pytest.approx(0, abs=1e-9)
    t, i = plant.spikes()
    assert np.diff(t[i == 0]).mean() == pytest.approx(limit_cycle().period_ms, rel=5e-3)


def test_coupling_against_its_printed_sum():
    plant = CoupledNeurons({"D": 0.0, "n": 4, "alpha": 0.3}, seed=SEED)
    v, n = np.array([-60.0, -55.0, -70.0, -40.0]), np.full(4, 0.4)
    plant.V[:], plant.n[:] = v, n
    plant.step(1e-5, StimCommand(amplitude=1.5))
    alone = np.array([rhs(a, b, P)[0] for a, b in zip(v, n)])
    want = [0.3 / 4 * sum(b - a for b in v) + 1.5 for a in v]
    assert np.allclose((plant.V - v) / 0.01 - alone, want, atol=1e-8)


@pytest.mark.parametrize("noise, size", [("white", np.sqrt(4 * 0.01)), ("per_step", 2 * 0.01)])
def test_noise_readings_have_the_step_size_they_claim(noise, size):
    quiet = CoupledNeurons({"D": 0.0, "n": 4000}, seed=SEED)
    loud = CoupledNeurons({"D": 2.0, "n": 4000, "noise": noise}, seed=SEED)
    for p in (quiet, loud):
        p.step(1e-5, StimCommand())
    assert (loud.V - quiet.V).std() == pytest.approx(size, rel=0.05)


def test_order_parameter():
    t = np.arange(0, 100, 10.0)
    at = np.array([25.0, 47.0])
    same = order_parameter(np.concatenate([t, t]), np.repeat([0, 1], len(t)), 2, at)
    opposite = order_parameter(np.concatenate([t, t + 5]), np.repeat([0, 1], len(t)), 2, at)
    assert np.allclose(same, 1) and np.allclose(opposite, 0, atol=1e-9)
    assert np.isnan(order_parameter(np.empty(0), np.empty(0), 2, at)).all()
