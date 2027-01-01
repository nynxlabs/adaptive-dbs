"""The supervised dual-parameter controller and scores of Fleming, Senneff & Lowery 2023.

Hand-made signals only: these check our code against the paper's equations and tables, not its
results.
"""
import numpy as np
import pytest

from adapters.interface import (
    Observation,
    PlantCapabilities,
    Pulses,
    SignalNeed,
    SignalSpec,
    StepResult,
    StimLimits,
    StimState,
)
from adapters.pairing import Adapter, check_pair
from adapters.pulses import PulseClock
from adapters.scenarios.fleming2023 import (
    REFERENCE_POWER_UW,
    mean_error,
    mean_power_uW,
    normalized_power,
)
from controllers.parkinsons.fleming2023 import MultivariableController

EMG = SignalNeed("emg_arv", "a.u.")
SPECS = {n: SignalSpec(n, u, 50.0) for n, u in
         (("beta_arv", "uV"), ("tremor_arv", "a.u."), ("emg_arv", "a.u."))}
REST, MOVE = 0.0, 2.0  # EMG levels around the made-up threshold of 1


def obs(beta=0.5, tremor=15.0, emg=REST):
    v = {"beta_arv": beta, "tremor_arv": tremor, "emg_arv": emg}
    return Observation(0.0, 0.02, {k: np.array([x]) for k, x in v.items()}, SPECS)


def ctrl(**kw):
    return MultivariableController(emg=EMG, emg_threshold=1.0, **kw)


def amps(c, n, **kw):
    return [c.act(obs(**kw)).amplitude for _ in range(n)]


def test_the_emg_threshold_has_no_default():
    with pytest.raises(ValueError, match="threshold"):
        MultivariableController(emg=EMG)
    with pytest.raises(ValueError, match="limits"):
        ctrl(amplitude_limit_mA=2.0)


@pytest.mark.parametrize("emg, kp, ti, signal", [
    (MOVE, 0.11, 0.2, {"beta": 1.0}),      # Table 1: a normalized error of 1 on each biomarker
    (REST, 0.63, 1.0, {"tremor": 30.0}),
])
def test_each_controller_follows_equation_1(emg, kp, ti, signal):
    got = amps(ctrl(), 5, emg=emg, **signal)
    assert got == pytest.approx([kp * (1 + 0.02 * k / ti) for k in range(1, 6)])


def test_supervisor_ignores_the_other_biomarker():
    assert amps(ctrl(), 3, emg=REST, beta=5.0) == [0, 0, 0]
    assert amps(ctrl(), 3, emg=MOVE, tremor=500.0) == [0, 0, 0]


def test_output_stays_in_bounds_and_comes_off_them():
    c = ctrl()
    assert amps(c, 400, emg=MOVE, beta=5.0)[-1] == 3.0
    assert c.act(obs(emg=MOVE, beta=0.0)).amplitude < 3.0  # no wind-up
    assert amps(c, 400, emg=MOVE, beta=0.0)[-1] == 0.0


def test_handover_ramps_down_at_the_rate_limit_then_starts_fresh():
    c = ctrl()
    assert amps(c, 400, emg=MOVE, beta=5.0)[-1] == 3.0
    ramp = amps(c, 13, emg=REST, tremor=30.0)
    assert ramp[:12] == pytest.approx([3 - 0.24 * k for k in range(1, 13)])  # 3 mA in 250 ms
    assert ramp[12] == 0.0
    assert amps(c, 1, emg=REST, tremor=30.0) == pytest.approx([0.63 * 1.02])


def test_a_switch_back_during_the_ramp_finishes_it():
    c = ctrl()
    amps(c, 400, emg=MOVE, beta=5.0)
    amps(c, 3, emg=REST)
    back = amps(c, 11, emg=MOVE, beta=1.0)
    assert back[9] == 0.0 and back[10] == pytest.approx(0.11 * 1.1)


def test_pulse_duration_stays_at_60_us_without_or_below_a_limit():
    for c in (ctrl(), ctrl(amplitude_limit_mA=2.25)):
        assert {c.act(obs(emg=REST)).pulse_width_ms for _ in range(60)} == {0.060}


@pytest.mark.parametrize("limit, kp", [(2.25, 43.4), (1.50, 28.1), (1.25, 25.2)])
def test_second_loop_lengthens_the_pulse_above_its_limit(limit, kp):
    c = ctrl(amplitude_limit_mA=limit)
    c.act(obs())
    c._recent.extend([3.0] * 50)  # as if 3 mA had been held for 1000 ms
    c._calls = 10
    e = (3.0 - limit) / limit
    want = min(60 + kp * e * (1 + 0.2 / 1.2), 120)
    assert c.act(obs()).pulse_width_ms * 1000 == pytest.approx(want)


def test_second_loop_acts_every_tenth_call_on_a_1000_ms_mean():
    c = ctrl(amplitude_limit_mA=1.25)
    pw = [c.act(obs(emg=MOVE, beta=5.0)).pulse_width_ms for _ in range(400)]
    changes = [k for k in range(1, 400) if pw[k] != pw[k - 1]]
    assert changes and all(k % 10 == 0 for k in changes)
    assert pw[-1] == 0.120 and c._recent.maxlen == 50


def test_single_controllers_for_the_papers_comparison():
    c = MultivariableController(only="beta")
    assert [s.name for s in c.needs.signals] == ["beta_arv"]
    assert amps(c, 1, beta=1.0, emg=REST) == pytest.approx([0.11 * 1.1])


def test_reset_repeats_a_run():
    c = ctrl(amplitude_limit_mA=1.25)
    first = [c.act(obs(emg=MOVE, beta=2.0)) for _ in range(100)] + [c.act(obs(tremor=40.0)) for _ in range(100)]
    c.reset(0)
    assert first == [c.act(obs(emg=MOVE, beta=2.0)) for _ in range(100)] + [c.act(obs(tremor=40.0)) for _ in range(100)]


class ToyLoop:
    """Not a model of anything: each level falls in proportion to amplitude x pulse width, and the "muscle" moves from 20 s on."""

    capabilities = PlantCapabilities(
        StimLimits(frequency_hz=(0, 250), amplitude=(0, 3), amplitude_units="mA", pulse_width_ms=(0.06, 0.12), on_off=True),
        tuple(SPECS.values()), 0.02, StimState(130, 0, 0.06, False))

    def __init__(self, seed=0):
        self.reset(seed)

    def _observe(self, t0):
        left = max(0.0, 1 - self.stim.amplitude * self.stim.pulse_width_ms / 0.15)
        t1 = self.n * 0.02
        v = {"beta_arv": 1.5 * left, "tremor_arv": 40 * left, "emg_arv": MOVE if t1 >= 20 else REST}
        return Observation(t0, t1, {k: np.array([x]) for k, x in v.items()}, SPECS)

    def reset(self, seed=None):
        self.seed, self.n, self.stim, self.clock = seed or 0, 0, self.capabilities.initial_stim, PulseClock()
        return self._observe(0.0)

    def step(self, duration_s, command):
        t0 = self.n * 0.02
        self.stim, self.n = self.stim.apply(command), self.n + round(duration_s / 0.02)
        return StepResult(self._observe(t0), self.clock.pulses(t0, self.n * 0.02, self.stim), self.stim)


def test_it_holds_both_targets_in_a_closed_loop():
    def levels(limit):
        trace = Adapter(ctrl(amplitude_limit_mA=limit), ToyLoop()).run(60.0, 0)
        stim = [(r.stim.amplitude, r.stim.pulse_width_ms) for r in trace.records]
        assert trace.signal("tremor_arv")[995] == pytest.approx(15.0, rel=0.05)
        assert trace.signal("beta_arv")[-1] == pytest.approx(0.5, rel=0.05)
        assert 0.0 in [a for a, _ in stim[1000:1020]]  # down to zero between the two controllers
        return stim[-1]

    amplitude, width = levels(None)
    assert amplitude > 1.5 and width == 0.060
    amplitude, width = levels(1.25)  # a longer pulse brings the amplitude down to the limit
    assert amplitude == pytest.approx(1.25, abs=0.1) and width > 0.060


def test_it_pairs_only_with_a_plant_that_takes_pulse_duration():
    def caps(pw):
        return PlantCapabilities(
            StimLimits(frequency_hz=(0, 250), amplitude=(0, 3), amplitude_units="mA", pulse_width_ms=pw,
                       on_off=True), tuple(SPECS.values()), 0.02, StimState(130, 0, 0.06, False))
    assert check_pair(ctrl().needs, caps((0.06, 0.12))) == []
    assert check_pair(ctrl().needs, caps(None))


def test_mean_error_is_rectified_and_relative_to_dbs_off():
    assert mean_error([1.0, 0.0], 0.5, [1.5, 1.5]) == pytest.approx(0.25)
    assert mean_error([0.1, 0.4], 0.5, [1.0]) == 0
    with pytest.raises(ValueError):
        mean_error([1.0], 0.5, [0.4])


def test_power_of_the_open_loop_reference_is_one():
    p = Pulses(np.arange(130) / 130, np.full(130, 2.5), np.full(130, 0.060))
    assert mean_power_uW(p, 1.0) == pytest.approx(24.375) == pytest.approx(REFERENCE_POWER_UW)
    assert normalized_power(p, 1.0) == pytest.approx(1.0)
    half = Pulses(p.times_s, p.amplitude / 2, p.pulse_width_ms * 2)  # same charge, half the power
    assert normalized_power(half, 1.0) == pytest.approx(0.5)
