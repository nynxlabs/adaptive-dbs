"""Weerasinghe 2019: the printed equations against each other and against the simulated population."""
import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.essential_tremor.weerasinghe2019 import Fourier, Kuramoto, WeerasinghePlant
from plants.essential_tremor.weerasinghe2019 import params as p
from plants.essential_tremor.weerasinghe2019.model import pulse_response, snapshots
from plants.essential_tremor.weerasinghe2019.response import (
    amplitude_response,
    arc_multiplier,
    arc_prc_correlation,
    coupling_for,
    peak_rho,
    phase_response,
    prc_multiplier,
    reduced_rate,
    steady_rho,
)

GENERAL = Fourier(0.7, (0.3, -1.1, 0.4), (-0.8, 0.2, 0.0, 0.9))
CONFIG = {"rho": 0.7, "z": p.Z_FIRST, "n": 200, "settle_s": 1.0, "frequencies": "quantile"}


def poisson_population(rho, psi, n=20000):
    """Phases spread as the ansatz says (Eq. 16 summed over frequencies): <exp(i m theta)> = r^m."""
    u = 2 * np.pi * (np.arange(n) + 0.5) / n
    w = np.exp(1j * u)
    return np.angle((w + rho) / (1 + rho * w)) + psi


@pytest.mark.parametrize("rho", [0.2, 0.6, 0.9])
@pytest.mark.parametrize("z", [p.Z_FIRST, p.Z_THIRD, p.Z_FRACTION, GENERAL])
def test_response_curves_match_a_population_with_the_ansatz(rho, z):
    psi = np.array([0.4, 2.5, 4.4])
    theta = np.stack([poisson_population(rho, a) for a in psi])
    got_rho, got_psi, arc, prc = pulse_response(theta, z, 0.04)
    np.testing.assert_allclose(got_rho, rho, atol=1e-9)
    np.testing.assert_allclose(got_psi, psi, atol=1e-9)
    np.testing.assert_allclose(arc, amplitude_response(rho, psi, z, 0.04), atol=2e-5)
    np.testing.assert_allclose(prc, phase_response(rho, psi, z, 0.04), atol=2e-5)


def test_the_curves_are_the_stimulated_part_of_eq_25():
    r = 0.6 * np.exp(1j * np.array([0.3, 2.0, 5.0]))
    kw = dict(omega0=30.0, gamma=1.0, k=3.0, z=GENERAL)
    push = (reduced_rate(r, intensity=0.5, **kw) - reduced_rate(r, intensity=0.0, **kw)) / (r / np.abs(r))
    np.testing.assert_allclose(push.real, amplitude_response(np.abs(r), np.angle(r), GENERAL, 0.5))
    np.testing.assert_allclose(push.imag / np.abs(r), phase_response(np.abs(r), np.angle(r), GENERAL, 0.5))


def test_simple_case_reduces_to_eq_19_22_23():
    rho, psi, i = 0.4, 1.1, 0.3
    assert amplitude_response(rho, psi, p.Z_FIRST, i) == pytest.approx(i / 2 * (1 - rho**2) * np.cos(psi))
    assert phase_response(rho, psi, p.Z_FIRST, i) == pytest.approx(-i / (2 * rho) * (1 + rho**2) * np.sin(psi))
    r = rho * np.exp(1j * psi)
    expected = (30j - 1) * r + 3 * r / 2 * (1 - rho**2) + i / 2 * (1 - r**2)
    assert reduced_rate(r, omega0=30, gamma=1, k=3, z=p.Z_FIRST, intensity=i) == pytest.approx(expected)


def test_amplitude_multipliers_peak_where_eq_28_says():
    rho = np.linspace(1e-3, 1, 100001)
    for m in (1, 2, 3, 6):
        assert rho[np.argmax(arc_multiplier(rho, m))] == pytest.approx(peak_rho(m), abs=2e-3)
        slope = np.diff(prc_multiplier(rho, m))
        assert (slope < 0).all() if m == 1 else (slope > 0).all()
    # Fig. 4a's text: for the third harmonic larger at 0.70 than at 0.35, smaller again at 0.90
    low, mid, high = arc_multiplier(np.array(p.RHO_FIG4), 3)
    assert mid > low and mid > high


def test_coupling_sets_the_settled_amplitude():
    assert steady_rho(float(coupling_for(0.7))) == pytest.approx(0.7)
    assert steady_rho(1.9) == 0.0
    rate = reduced_rate(0.7, omega0=30, gamma=1, k=float(coupling_for(0.7)), z=p.Z_FIRST, intensity=0)
    assert rate.real == pytest.approx(0, abs=1e-12)


def test_one_harmonic_gives_a_perfect_correlation():
    psi = 2 * np.pi * np.arange(24) / 24
    for m in range(1, 5):
        z = Fourier(0.5, tuple(np.eye(4)[m - 1] * 0.6), tuple(np.eye(4)[m - 1] * -1.2))
        assert arc_prc_correlation(amplitude_response(0.6, psi, z, 1), phase_response(0.6, psi, z, 1), psi) == pytest.approx(1)


def test_step_is_the_pairwise_sum_of_eq_12():
    net = Kuramoto([2.5, 4.0], n=40, start="random", seed=3)
    theta = net.theta.copy()
    pull = np.sin(theta[:, None, :] - theta[:, :, None]).mean(-1)
    expected = theta + 0.001 * (net.omega + net.k[:, None] * pull + 5.0 * GENERAL(theta))
    r = net.step(5.0, GENERAL)
    np.testing.assert_allclose(r, np.exp(1j * theta).mean(-1))
    np.testing.assert_allclose(np.exp(1j * net.theta), np.exp(1j * expected))


def test_pulse_response_is_the_difference_a_pulse_makes_over_one_step():
    a, b = (Kuramoto(4.0, n=500, start="random", frequencies="quantile", gamma=0.1, seed=1) for _ in range(2))
    a.settle(0.5), b.settle(0.5)
    _, _, arc, prc = pulse_response(a.theta, GENERAL, 30.0)
    a.step(30.0, GENERAL), b.step()
    ra, rb = a.order[0], b.order[0]
    assert arc[0] == pytest.approx((abs(ra) - abs(rb)) / 0.001, rel=0.02)
    assert prc[0] == pytest.approx(np.angle(ra / rb) / 0.001, rel=0.02)


def test_a_fraction_of_a_small_pulse_scales_the_curves():
    # linear in the pulse: half the (exchangeable) oscillators, half the effect
    theta = np.tile(poisson_population(0.6, 2.0, 4000), (1, 2))   # two identical halves
    _, _, arc, prc = pulse_response(theta, p.Z_FRACTION, 0.04)
    _, _, half_arc, half_prc = pulse_response(theta, p.Z_FRACTION, 0.04, fraction=0.5)
    assert half_arc[0] == pytest.approx(arc[0] / 2, rel=1e-3)
    assert half_prc[0] == pytest.approx(prc[0] / 2, rel=1e-3)


def test_snapshots_catch_each_phase_within_one_step():
    net = Kuramoto(coupling_for([0.6, 0.9]), n=300, frequencies="quantile")
    net.settle(1.0)
    phases = 2 * np.pi * np.arange(12) / 12
    r = np.exp(1j * snapshots(net, phases)).mean(-1)
    late = np.mod(np.angle(r) - phases, 2 * np.pi)
    assert late.shape == (2, 12) and (late < 0.06).all()


def test_plant_settles_repeats_and_steps_in_pieces():
    plant = WeerasinghePlant({**CONFIG, "settle_s": 5.0}, seed=2)
    assert isinstance(plant, Plant)
    first = plant.reset()
    assert first.latest("rho") == pytest.approx(0.7, abs=0.08)
    on = StimCommand(frequency_hz=20.0, amplitude=50.0, on=True)
    whole = plant.step(0.2, on)
    assert len(whole.pulses) == 4 and whole.observation.values["rho"].shape == (200,)
    plant.reset()
    parts = [plant.step(0.05, on) for _ in range(4)]
    for name in ("activity", "rho", "psi_rad"):
        np.testing.assert_array_equal(np.concatenate([s.observation.values[name] for s in parts]), whole.observation.values[name])
    np.testing.assert_allclose(np.concatenate([s.pulses.times_s for s in parts]), whole.pulses.times_s)
    v = whole.observation.values
    np.testing.assert_allclose(v["activity"], v["rho"] * np.cos(v["psi_rad"]), atol=1e-12)


def test_plant_fires_every_step_at_its_top_rate():
    plant = WeerasinghePlant(CONFIG)
    plant.reset()
    assert len(plant.step(0.1, StimCommand(frequency_hz=1000.0, on=True)).pulses) == 100


def test_plant_refuses_what_it_cannot_do():
    with pytest.raises(ValueError, match="either"):
        WeerasinghePlant({"z": p.Z_FIRST})
    with pytest.raises(ValueError, match="either"):
        WeerasinghePlant({"rho": 0.5})
    plant = WeerasinghePlant(CONFIG)
    plant.reset()
    with pytest.raises(StimCommandError):
        plant.step(0.01, StimCommand(pulse_width_ms=0.06))
    with pytest.raises(ValueError, match="whole number"):
        plant.step(0.0005, StimCommand())
