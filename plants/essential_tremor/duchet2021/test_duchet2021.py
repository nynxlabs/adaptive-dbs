"""The model and its plant on made-up parameters. Nothing here says anything about the paper's patients."""
from dataclasses import replace

import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.essential_tremor.duchet2021 import DuchetPlant, drift, fixed_point, jacobian, simulate
from plants.essential_tremor.duchet2021 import params as P
from plants.essential_tremor.duchet2021 import similar_work as S
from plants.essential_tremor.duchet2021.toy import TOY

QUIET = replace(TOY, zeta=0.0)


def test_equation_1_by_hand():
    p = P.WCParams(w_EE=2.0, w_IE=3.0, w_EI=4.0, eta_E=0.5, eta_I=-1.0, nu_s=0.1, beta=5.0, zeta=0.0)
    E, I = 0.3, 0.2
    dE = (-E + 1 / (1 + np.exp(-5 * (0.5 + 2 * E - 3 * I - 1)))) / 0.1
    dI = (-I + 1 / (1 + np.exp(-5 * (-1.0 + 4 * E - 1)))) / 0.1
    assert drift(p, np.array([E, I])) == pytest.approx([dE, dI])


def test_toy_is_a_stable_focus():
    x = fixed_point(TOY, (0.4, 0.6))
    assert x == pytest.approx([0.5, 0.5])
    J = jacobian(TOY, x)
    h = 1e-6
    numeric = np.stack([(drift(TOY, x + d) - drift(TOY, x - d)) / (2 * h) for d in h * np.eye(2)], 1)
    assert J == pytest.approx(numeric, rel=1e-5)
    lam = np.linalg.eigvals(J)
    assert np.all(lam.real < 0) and 4 < lam.imag.max() / (2 * np.pi) < 6


def test_noise_scales_with_the_root_of_the_step():
    n = 20_000
    for dt in (0.001, 0.0001):
        x = simulate(TOY, np.full((n, 2), 0.5), 1, dt, np.random.default_rng(0))[1]
        assert x.std(0) == pytest.approx(TOY.zeta * np.sqrt(dt), rel=0.03)


def test_plant_matches_the_model_and_its_seed():
    plant = DuchetPlant(TOY, 3, max_amplitude=0.1)
    assert isinstance(plant, Plant)
    out = plant.step(0.05, StimCommand())
    x = simulate(TOY, np.array([0.5, 0.5]), 50, 0.001, np.random.default_rng(3))
    assert out.observation.values["E"] == pytest.approx(x[1:, 0]) and out.observation.values["I"] == pytest.approx(x[1:, 1])
    plant.reset()
    parts = np.concatenate([plant.step(0.01, StimCommand()).observation.values["E"] for _ in range(5)])
    assert np.array_equal(parts, out.observation.values["E"])


def test_a_pulse_raises_E_only_before_its_step():
    plant = DuchetPlant(QUIET, max_amplitude=0.1)
    out = plant.step(0.001, StimCommand(on=True, amplitude=0.02))
    kicked = np.array([0.52, 0.5])
    expected = kicked + 0.001 * drift(QUIET, kicked)
    assert [out.observation.latest("E"), out.observation.latest("I")] == pytest.approx(expected)
    assert len(out.pulses) == 1 and out.pulses.amplitude[0] == 0.02
    assert len(plant.step(0.05, StimCommand(on=False)).pulses) == 0


def test_130_hz_pulse_count_and_limits():
    plant = DuchetPlant(QUIET, max_amplitude=0.1)
    whole = plant.step(1.0, StimCommand(on=True, amplitude=0.001, frequency_hz=130.0))
    assert len(whole.pulses) == 130
    plant.reset()
    split = [plant.step(0.001, StimCommand(on=True, amplitude=0.001, frequency_hz=130.0)) for _ in range(1000)]
    assert sum(len(s.pulses) for s in split) == 130
    assert split[-1].observation.latest("E") == pytest.approx(whole.observation.latest("E"), abs=1e-9)
    with pytest.raises(StimCommandError):
        plant.step(0.001, StimCommand(amplitude=0.2))
    with pytest.raises(StimCommandError):
        plant.step(0.001, StimCommand(pulse_width_ms=0.1))
    with pytest.raises(ValueError):
        plant.step(0.0015, StimCommand())


def test_printed_settings():
    assert set(P.PATIENTS) == set(P.DELTA_E0) == set(P.STIM_RATIOS) == set(P.BIN) == set(P.FULL_PERIODS)
    # 'smaller ratios are used for patient 5 because of ... the comparatively larger dE0' (section 3.4)
    assert P.DELTA_E0[5] > max(P.DELTA_E0[1], P.DELTA_E0[6]) and max(P.STIM_RATIOS[5]) < max(P.STIM_RATIOS[1])


def test_similar_work_fits_are_the_printed_ones():
    """Table 2 of the 2020 paper against what else it prints about the same fits, and against the 2021 paper's Table A."""
    assert S.TABLE_2_DELTA_E == P.DELTA_E0
    for n, p in S.PATIENT_FITS.items():
        J = jacobian(p, fixed_point(p))
        assert J == pytest.approx(np.array(S.JACOBIANS[n]), rel=5e-4)
        lam = np.linalg.eigvals(J)[0]
        assert lam.real < 0 and -lam.real / abs(lam.imag) == pytest.approx(S.DECAY_RATIO[n], abs=5e-4)


def test_a_pulse_in_the_update_isnt_seen_by_that_steps_drift():
    plant = DuchetPlant(QUIET, max_amplitude=0.1, pulse_in_update=True)
    out = plant.step(0.001, StimCommand(on=True, amplitude=0.02)).observation
    assert [out.latest("E"), out.latest("I")] == pytest.approx([0.52, 0.5])   # the toy starts at its fixed point
