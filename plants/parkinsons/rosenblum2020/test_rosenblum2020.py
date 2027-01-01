"""The code of the Rosenblum 2020 ensembles, on small or made-up settings: not the paper's results."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.parkinsons.rosenblum2020 import MEAN_X, MEAN_Y, Ensemble, EnsembleConfig, RosenblumPlant


def _rates(model, n, w, coupling, px, py):
    """Eqs. 1 and 10 written out again, for the comparison only."""
    def bvp(t, s):
        x, y = s.reshape(2, n)
        return np.r_[x - x**3 / 3 - y + w + coupling * x.mean() + px, 0.1 * (x - 0.8 * y + 0.7) + py]

    def rossler(t, s):
        x, y, z = s.reshape(3, n)
        return np.r_[-w * y - z + coupling * x.mean() + px, w * x + 0.15 * y + py, 0.4 + z * (x - 8.5)]
    return {"bvp": bvp, "rossler": rossler}[model]


@pytest.mark.parametrize("model", ["bvp", "rossler"])
def test_matches_an_independent_solver(model):
    config = getattr(EnsembleConfig, model)(psi=0.7, n=5, coupling=0.17)
    e = Ensemble(config, 90_001)
    start, steps, pulse = e.state.copy(), round(4.0 / config.dt), -0.3
    out = e.advance(steps, pulse)
    rate = _rates(model, 5, e.drive, 0.17, pulse * math.cos(0.7), pulse * math.sin(0.7))
    ref = solve_ivp(rate, (0, steps * config.dt), start.ravel(), rtol=1e-11, atol=1e-12).y[:, -1].reshape(start.shape)
    np.testing.assert_allclose(e.state, ref, atol=1e-5)
    np.testing.assert_allclose(out[-1], e.state[:2].mean(axis=1), rtol=1e-12)


def test_drive_follows_the_printed_spread():
    assert Ensemble(EnsembleConfig.bvp(psi=0.0, n=200_000), 90_002).drive.mean() == pytest.approx(0.6, abs=2e-3)
    w = Ensemble(EnsembleConfig.rossler(psi=0.0, n=200_000), 90_002).drive
    assert (w.mean(), w.std()) == (pytest.approx(1.0, abs=5e-4), pytest.approx(0.02, rel=0.02))


def test_plant_interface():
    config = EnsembleConfig.bvp(psi=0.0, n=8, dt=0.025)
    a, b = (RosenblumPlant(config, 90_003, max_amplitude=0.2, hold_steps=2) for _ in range(2))
    assert isinstance(a, Plant) and a.capabilities.min_step_s == pytest.approx(0.05)
    first = a.reset()
    assert len(first.values[MEAN_X]) == 1
    whole = a.step(1.0, StimCommand(amplitude=-0.1, on=True))
    parts = [b.step(0.05, StimCommand(amplitude=-0.1, on=True)) for _ in range(20)]
    np.testing.assert_allclose(whole.observation.values[MEAN_Y],
                               np.concatenate([p.observation.values[MEAN_Y] for p in parts]), rtol=1e-12)
    assert len(whole.pulses) == 20 and np.all(whole.pulses.amplitude == -0.1)
    assert len(a.step(0.05, StimCommand(on=False)).pulses) == 0
    np.testing.assert_array_equal(a.reset().values[MEAN_X], first.values[MEAN_X])
    with pytest.raises(StimCommandError):
        a.step(0.05, StimCommand(amplitude=0.3))
    with pytest.raises(ValueError):
        a.step(0.03, StimCommand())


def test_divergence_is_an_error():
    e = Ensemble(EnsembleConfig.rossler(psi=0.0, n=3), 90_004)
    e.state[2] = 1e200
    e.state[0] = 1e200
    with pytest.raises(FloatingPointError):
        e.advance(10)
