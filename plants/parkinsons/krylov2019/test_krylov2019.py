"""Wiring tests: small ensembles and short runs. None of them is a result about the paper."""
import dataclasses

import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.parkinsons.krylov2019 import (
    BVDP, BVDP_BALANCED, BVDP_RECT, HR, HR_BALANCED, SIGNAL_X, Ensemble, EnsemblePlant, PlantConfig, PulseShape,
)
from plants.parkinsons.krylov2019 import analysis as an

SMALL = {"bvdp": dataclasses.replace(BVDP, n=20), "hr": dataclasses.replace(HR, n=20)}


def rhs(kind, s, cur, eps, c):
    """Eq. (1) and (2), written out a second time."""
    if kind == "bvdp":
        x, y = s
        return np.stack([x - x**3 / 3 - y + cur + eps * x.mean() + c, 0.1 * (x - 0.8 * y + 0.7)])
    x, y, z = s
    return np.stack([3 * x**2 - x**3 + y - z + cur + eps * x.mean() + c, 1 - 5 * x**2 - y,
                     0.006 * (4 * (x + 1.56) - z)])


@pytest.mark.parametrize("kind", ["bvdp", "hr"])
def test_steps_match_a_plain_rk4(kind):
    e = Ensemble(SMALL[kind], 3)
    s, h, p = e.state.copy(), e.params.dt, e.params
    c = np.random.default_rng(0).uniform(-1, 1, 200)
    means = []
    for ci in c:
        def f(u):
            return rhs(kind, u, e.currents, p.eps, ci)
        k1 = f(s)
        k2 = f(s + h / 2 * k1)
        k3 = f(s + h / 2 * k2)
        k4 = f(s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        means.append(s[:2].mean(axis=1))
    x, y = e.advance(c)
    np.testing.assert_allclose(e.state, s, atol=1e-8)
    np.testing.assert_allclose(np.stack([x, y], 1), means, atol=1e-8)


@pytest.mark.parametrize("kind", ["bvdp", "hr"])
def test_fourth_order(kind):
    """Halving the step cuts the error about 16 times."""
    def end(div):
        e = Ensemble(dataclasses.replace(SMALL[kind], dt=0.1 / div), 1)
        e.advance(np.full(10 * div, 0.1))
        return e.state

    ref = end(32)
    ratio = np.abs(end(2) - ref).max() / np.abs(end(4) - ref).max()
    assert 11 < ratio < 23


def test_time_averages_obey_the_linear_equations():
    """dy/dt averages to zero over a long run, so 0.8 <Y> = <X> + 0.7 whatever the dynamics."""
    e = Ensemble(SMALL["bvdp"], 0)
    e.advance(np.zeros(5000))
    x, y = e.advance(np.zeros(100_000))
    assert 0.8 * y.mean() == pytest.approx(x.mean() + 0.7, abs=2e-3)


def test_currents_have_the_right_spread():
    for p in (BVDP, HR):
        cur = Ensemble(dataclasses.replace(p, n=200_000), 0).currents
        assert cur.mean() == pytest.approx(p.i_mean, abs=4 * p.i_sd / 200_000**0.5)
        assert cur.std() == pytest.approx(p.i_sd, rel=0.02)


@pytest.mark.parametrize("shape", [BVDP_BALANCED, HR_BALANCED, PulseShape(tau1=2, tau2=7, interval=4)])
def test_balanced_pulses_carry_no_charge(shape):
    assert sum(shape.wave()) == pytest.approx(0)
    plant = make(pulse=shape)
    total = sum(plant._stimulation(a, 1).sum() for a in (0.3, -1.0, 0.7)) + plant._tail.sum()
    assert total == pytest.approx(0)


def test_overlapping_pulses_add_up():
    """3-step pulses, one every 2 steps."""
    plant = make(pulse=BVDP_BALANCED)
    c = np.concatenate([plant._stimulation(1.0, 1), plant._stimulation(0.4, 1), plant._stimulation(0.0, 1)])
    np.testing.assert_allclose(c, [1.0, -0.5, 0.4 - 0.5, -0.2, -0.2, 0.0])


def make(kind="bvdp", pulse=BVDP_RECT, spinup=20.0, seed=0):
    return EnsemblePlant(PlantConfig(ensemble=SMALL[kind], pulse=pulse, spinup=spinup), seed)


@pytest.mark.parametrize("kind", ["bvdp", "hr"])
def test_plant_interface(kind):
    plant = make(kind)
    assert isinstance(plant, Plant)
    dt = plant.capabilities.min_step_s
    assert dt == pytest.approx(5 * SMALL[kind].dt)
    first = plant.reset(4).values[SIGNAL_X]
    assert len(first) == round(20 / SMALL[kind].dt)
    a = [plant.step(dt, StimCommand(amplitude=v, on=True)) for v in (0.5, -0.5)]
    assert a[1].observation.t_end_s == pytest.approx(2 * dt) and len(a[1].observation.values[SIGNAL_X]) == 5
    assert a[1].pulses.amplitude.tolist() == [-0.5] and a[1].pulses.times_s[0] == pytest.approx(dt)
    np.testing.assert_array_equal(first, plant.reset().values[SIGNAL_X])
    np.testing.assert_array_equal(a[0].observation.values[SIGNAL_X],
                                  plant.step(dt, StimCommand(amplitude=0.5, on=True)).observation.values[SIGNAL_X])
    with pytest.raises(StimCommandError):
        plant.step(dt, StimCommand(amplitude=1.1))
    with pytest.raises(ValueError):
        plant.step(1.5 * dt, StimCommand())
    assert len(plant.step(dt, StimCommand(on=False)).pulses) == 0


def test_one_long_step_equals_many_short_ones():
    for shape in (BVDP_RECT, BVDP_BALANCED):
        a, b = make(pulse=shape), make(pulse=shape)
        dt, cmd = a.capabilities.min_step_s, StimCommand(amplitude=0.3, on=True)
        whole = a.step(7 * dt, cmd).observation.values[SIGNAL_X]
        parts = [b.step(dt, cmd).observation.values[SIGNAL_X] for _ in range(7)]
        np.testing.assert_array_equal(whole, np.concatenate(parts))


def test_restart_keeps_the_currents_and_changes_the_start():
    plant = make()
    cur, x = plant.ensemble.currents.copy(), plant.reset().values[SIGNAL_X]
    again = plant.restart().values[SIGNAL_X]
    np.testing.assert_array_equal(cur, plant.ensemble.currents)
    assert np.abs(again - x).max() > 1e-3


def test_measures_on_made_up_signals():
    t = np.arange(20_000)
    x = np.sin(2 * np.pi * t / 37.5) + 0.02 * np.random.default_rng(0).normal(size=len(t))
    assert an.period_steps(x) == pytest.approx(37.5, rel=1e-3)
    slow = np.sin(2 * np.pi * t / 37.5) * (1 + 0.3 * np.sin(2 * np.pi * t / 1111))
    assert an.cycle_height_sd(slow) > 5 * an.cycle_height_sd(x)
    assert np.isnan(an.period_steps(np.zeros(100)))
    assert an.suppression(3 * x, x) == pytest.approx(3)
    assert an.energy(np.array([0.5, -1.0]), 5) == pytest.approx(0.15)
