"""The phase-locked controller of Mirkhani et al. 2025: its trigger rule, and a run on the paper's plant."""
from __future__ import annotations

import numpy as np
import pytest

from adapters.interface import Plant, SignalNeed, StimCommand
from adapters.pairing import Adapter
from controllers.parkinsons.mirkhani2025 import PhaseLocked, PhaseTrigger, crossed
from plants.parkinsons.mirkhani2025 import ControlledPlant


def test_trigger_rule():
    assert crossed(-0.1, 0.1, 0.0) and not crossed(0.1, -0.1, 0.0)
    assert crossed(3.1, -3.1, np.pi) and not crossed(np.pi - 0.1, -np.pi + 0.1, 0.0)
    dt, w = 0.0005, 220.0
    trig = PhaseTrigger([0.0, np.pi / 2], 2 * np.pi / w)
    t = np.arange(1, 4001) * dt
    fires = np.array([trig(x, np.angle(np.exp(1j * (w * x + 0.5))) * np.ones(2)) for x in t])
    assert np.abs(fires.sum(0) - w * 2 / (2 * np.pi)).max() <= 1       # one per cycle
    phase = np.angle(np.exp(1j * (w * t + 0.5)))
    assert np.abs(phase[fires[:, 1]] - np.pi / 2).max() <= w * dt + 1e-9
    # crossings closer than 80% of a cycle to the last pulse are skipped
    trig = PhaseTrigger(0.0, 1.0)
    got = [bool(trig(x, p)[0]) for x, p in ((0, -1), (0.1, 1), (0.5, -1), (0.6, 1), (0.95, -1), (1.0, 1))]
    assert got == [False, True, False, False, False, True]


def test_plant_and_controller_on_the_interface():
    plant = ControlledPlant({"subject": "mc031"}, seed=2)
    assert isinstance(plant, Plant)
    p = plant.params
    ctrl = PhaseLocked(SignalNeed("beta_phase", "rad"), 0.0, cycle_s=p.cycle_s, amplitude=0.1,
                       control_period_s=p.dt, amplitude_units="rad")
    Adapter(ctrl, plant)                                  # the pair fits
    obs, times = plant.reset(), []
    ctrl.reset(0)
    for _ in range(2000):
        res = plant.step(p.dt, ctrl.act(obs))
        if len(res.pulses):
            assert len(res.pulses) == 1 and res.pulses.amplitude[0] == 0.1
            assert abs(obs.latest("beta_phase")) < np.pi / 2
            times.append(res.pulses.times_s[0])
        obs = res.observation
    assert 20 < len(times) < 45 and np.diff(times).min() > 0.8 * p.cycle_s
    # the plant is the network: same seed, same trace, however the steps are cut
    a, b = plant.reset(), None
    a = plant.step(0.05, StimCommand(on=True, amplitude=0.05, frequency_hz=100.0))
    plant.reset()
    b = [plant.step(0.01, StimCommand(on=True, amplitude=0.05, frequency_hz=100.0)) for _ in range(5)]
    assert len(a.pulses) == 5
    np.testing.assert_array_equal(a.observation.values["synchrony"],
                                  np.concatenate([r.observation.values["synchrony"] for r in b]))


@pytest.mark.parametrize("period_s", [0.0005, 0.005, 0.01])
def test_one_pulse_per_trigger_at_any_control_period(period_s):
    plant = ControlledPlant({"subject": "mc031"}, seed=2)
    def controller(period):
        return PhaseLocked(SignalNeed("beta_phase", "rad"), 0.0, cycle_s=plant.params.cycle_s, amplitude=0.05,
                           control_period_s=period, amplitude_units="rad")
    ctrl, obs, on, pulses = controller(period_s), plant.reset(), [], []
    Adapter(ctrl, plant)
    ctrl.reset(0)
    for _ in range(round(2.0 / period_s)):
        command = ctrl.act(obs)
        res = plant.step(period_s, command)
        on.append(command.on)
        pulses.append(len(res.pulses))
        obs = res.observation
    assert sum(on) > 30 and pulses == [int(x) for x in on]
    with pytest.raises(ValueError):
        controller(0.02)
