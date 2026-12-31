"""Phase-locked and hybrid stimulation (Weerasinghe et al. 2019): the rules, and one closed loop."""
import math

import numpy as np
import pytest

from adapters.interface import Observation, SignalSpec
from adapters.pairing import Adapter
from controllers.essential_tremor.weerasinghe2019 import HybridDBS, PhaseLocked
from plants.essential_tremor.weerasinghe2019 import WeerasinghePlant
from plants.essential_tremor.weerasinghe2019.params import Z_FIRST

DT = 0.001


def see(psi, rho=0.5):
    specs = {"psi_rad": SignalSpec("psi_rad", "rad", 1000.0), "rho": SignalSpec("rho", "1", 1000.0)}
    return Observation(0.0, DT, {"psi_rad": np.array([psi % (2 * math.pi)]), "rho": np.array([rho])}, specs)


def hybrid(**kw):
    return HybridDBS(**{"threshold": 0.6, "train_hz": 130.0, "train_intensity": 9.0, "target_phase_rad": math.pi,
                        "intensity": 4.0, "control_period_s": DT} | kw)


@pytest.mark.parametrize("target", [0.0, 1.0, math.pi, 6.2])
def test_one_pulse_per_cycle_just_after_the_target(target):
    c = PhaseLocked(target_phase_rad=target, intensity=2.0, control_period_s=DT)
    psi = 0.5 + 0.03 * np.arange(1, 2 * 210)
    fired = [x for x in psi if c.act(see(x)).on]
    assert len(fired) == 2
    assert all((x - target) % (2 * math.pi) < 0.03 for x in fired)


def test_backward_phase_gives_no_pulse():
    c = PhaseLocked(target_phase_rad=1.0, intensity=2.0, control_period_s=DT)
    assert not any(c.act(see(x)).on for x in np.arange(1.3, 0.7, -0.05))


def test_hybrid_switches_on_the_threshold_and_keeps_following_the_phase():
    c = hybrid()
    train = c.act(see(3.10, rho=0.7))
    assert train.on and train.frequency_hz == 130.0 and train.amplitude == 9.0
    pulse = c.act(see(3.15, rho=0.6))                # at the threshold: phase-locked, and the target was passed
    assert pulse.on and pulse.frequency_hz == 1000.0 and pulse.amplitude == 4.0
    assert c.act(see(3.18, rho=0.6)).on is False


def test_every_setting_we_did_not_find_is_required():
    with pytest.raises(TypeError):
        HybridDBS(target_phase_rad=math.pi, intensity=1.0, control_period_s=DT)
    with pytest.raises(ValueError):
        hybrid(train_hz=0.0)


def test_closed_loop_pulses_land_on_the_phase_and_push_the_amplitude_its_way():
    config = {"rho": 0.6, "z": Z_FIRST, "n": 300, "settle_s": 4.0, "frequencies": "quantile"}
    end = {}
    for target in (0.0, math.pi):
        c = PhaseLocked(target_phase_rad=target, intensity=300.0, control_period_s=DT)
        trace = Adapter(c, WeerasinghePlant(config)).run(1.5, seed=0)
        assert 6 <= len(trace.pulses()) <= 9         # about 4.8 cycles a second
        end[target] = trace.signal("rho")[-200:].mean()
    assert end[math.pi] < 0.6 < end[0.0]             # Eq. 22: pi desynchronises, 0 synchronises


def test_hybrid_runs_on_the_plant():
    config = {"rho": 0.6, "z": Z_FIRST, "n": 100, "settle_s": 1.0, "frequencies": "quantile"}
    trace = Adapter(hybrid(threshold=0.55), WeerasinghePlant(config)).run(0.3, seed=0)
    assert set(trace.pulses().amplitude) <= {4.0, 9.0} and len(trace.pulses())
