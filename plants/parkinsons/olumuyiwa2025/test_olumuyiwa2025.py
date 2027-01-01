"""Olumuyiwa & Kumar 2025: the network, its learning rule, its pulses and its measures. No paper result is tested."""
import numpy as np
import pytest

from adapters import StimCommand, StimLimits
from adapters.interface import Plant
from plants.parkinsons.olumuyiwa2025 import Network, Readings, Stimulation, params as p, pulse_train, reach
from plants.parkinsons.olumuyiwa2025 import analysis as a
from plants.parkinsons.olumuyiwa2025.controlled import CYCLE_S, OlumuyiwaPlant
from plants.parkinsons.olumuyiwa2025.model import DELAY, N

STIM = Stimulation(spacing=0.05, centre="middle", width_is="phase")
LIMITS = StimLimits(frequency_hz=(5.0, 125.0), amplitude=(-200.0, 200.0), amplitude_units="mV", on_off=True)


def quiet(j_ei=300.0, **kw) -> Network:
    """No noise, no baseline, nobody near threshold, no wiring but what a test adds."""
    net = Network(j_ei, Readings(), 0, **kw)
    net._noise[:], net._mu[:], net.v[:], net._w[:] = 0.0, 0.0, 0.0, 0.0
    net.mask_ei[:] = False
    return net


def fire(net: Network, *neurons: int) -> None:
    net.v[list(neurons)] = 100.0
    spikes, _ = net.advance(1)
    assert sorted(spikes[:, 1]) == sorted(neurons)


def test_table_and_scaling():
    assert (p.C_CROSS, p.C_SAME) == (150.0, 500.0)
    assert p.A_LTD == pytest.approx(-1.1 * p.A_LTP) and p.TAU_LTD == pytest.approx(1.1 * p.TAU_LTP)  # III.B


def test_wiring():
    net = Network(200.0, Readings(w_ei_start="uniform"), 1, plastic=False)
    w = net._w
    e, i = slice(0, p.N_E), slice(p.N_E, N)
    for x, y, prob, sign in ((e, e, p.P_EE, 1), (e, i, p.P_EI, 1), (i, e, p.P_IE, -1), (i, i, p.P_II, -1)):
        assert np.mean(w[x, y] != 0) == pytest.approx(prob, rel=0.15)
        assert np.all(sign * w[x, y] >= 0)
    assert not np.diag(w).any()
    assert net.mean_weight_mv == pytest.approx(100.1, abs=2.0)  # 200 x 0.5005
    assert Network(300.0, Readings(), 1).mean_weight_mv == pytest.approx(250.0)  # the start of 300 is clipped to the upper limit


def test_membrane_decay_and_reset():
    net = quiet()
    net.v[:] = 10.0
    net.advance(100)  # 10 ms, one time constant
    assert net.v == pytest.approx(10.0 * 0.99 ** 100)
    fire(net, 3)
    assert net.v[3] == p.V_RESET


def test_synapse_delay_and_size():
    net = quiet(plastic=False)
    net._w[0, 450] = 2.0  # J W / C, mV
    fire(net, 0)
    net.advance(DELAY - 1)
    assert not net._x.any()
    net.advance(1)
    assert net._x[450] == pytest.approx(2.0) and np.count_nonzero(net._x) == 1
    area = 0.0
    for _ in range(300):
        net.advance(1)
        area += net._s[450] * p.DT_MS
    assert area == pytest.approx(2.0, rel=1e-3)  # the integral of S is W x 1 ms (Eqs. 3, 4)


@pytest.mark.parametrize("mode,expected", [("white", 1.0), ("per_step", np.sqrt(0.1))])
def test_noise_size(mode, expected):
    net = Network(300.0, Readings(noise=mode), 0)
    net._mu[:], net._w[:], net.v[:] = 0.0, 0.0, 0.0
    net.advance(500)
    v = []
    for _ in range(200):
        net.advance(50)
        v.append(net.v[p.N_E:].copy())
    assert np.std(v) == pytest.approx(expected * p.SIGMA_I / np.sqrt(2), rel=0.05)


@pytest.mark.parametrize("jump,scale", [("a0", (1.0, 1.0)), ("a0_over_tau", (1 / 20, 1 / 22))])
def test_learning_follows_the_order_of_spikes(jump, scale):
    def change(first, second, gap):
        net = Network(150.0, Readings(trace_jump=jump), 0)
        net._noise[:], net._mu[:], net.v[:], net._w[:] = 0.0, 0.0, 0.0, 0.0
        net.mask_ei[:] = False
        net.mask_ei[0, 0] = True
        net._w[0, p.N_E] = 0.5  # W = 0.5 at J_EI = 150
        fire(net, first)
        net.advance(gap - 1)
        fire(net, second)
        return net._w[0, p.N_E] - 0.5

    assert change(0, p.N_E, 20) == pytest.approx(0.005 * scale[0] * (1 - 0.1 / 20) ** 20)
    assert change(p.N_E, 0, 20) == pytest.approx(-1.1 * 0.005 * scale[1] * (1 - 0.1 / 22) ** 20)


def test_weights_stay_in_bounds_and_frozen_weights_stay():
    net = Network(300.0, Readings(), 0)
    net.advance(20_000)
    assert net.weights_mv.min() >= 10.0 - 1e-9 and net.weights_mv.max() <= 250.0 + 1e-9
    fixed = Network(300.0, Readings(), 0, plastic=False)
    before = fixed.weights_mv.copy()
    fixed.advance(5000)
    assert np.array_equal(before, fixed.weights_mv)


def test_same_seed_same_run():
    runs = [Network(300.0, Readings(), 7).advance(5000)[0] for _ in range(2)]
    split = Network(300.0, Readings(), 7)
    parts = [split.advance(2500)[0] for _ in range(2)]
    parts[1][:, 0] += 2500
    assert np.array_equal(*runs) and np.array_equal(runs[0], np.concatenate(parts))
    assert not np.array_equal(runs[0], Network(300.0, Readings(), 8).advance(5000)[0])


def test_pulse_train():
    drive, onsets = pulse_train(1000, 0, 100.0, 50.0, "phase")
    assert np.array_equal(drive[:, 0], -drive[:, 1]) and drive.sum() == 0
    assert np.all(drive[:20, 1] == 50) and np.all(drive[20:40, 1] == -50) and not drive[40:100].any()
    assert list(onsets) == list(range(0, 1000, 100))
    assert np.array_equal(pulse_train(1000, 0, 100.0, -50.0, "phase")[0], -drive)
    assert np.count_nonzero(pulse_train(1000, 0, 100.0, 50.0, "pulse")[0][:, 1]) == 200
    assert len(pulse_train(50_000, 0, 30.0, 1.0, "phase")[1]) == 150
    with pytest.raises(ValueError):
        pulse_train(1000, 0, 300.0, 50.0, "phase")


def test_reach():
    middle = reach(Stimulation(1.0, "middle", "phase"))
    e, i = middle[:p.N_E].reshape(20, 20), middle[p.N_E:].reshape(10, 10)
    assert e[10, 10] == i[5, 5] == 1.0
    assert e[10, 11] == pytest.approx(np.exp(-2)) and i[5, 6] == pytest.approx(np.exp(-4))
    formula = reach(Stimulation(1.0, "formula", "phase"))
    assert formula[:p.N_E].argmax() == 14 * 20 + 14  # sqrt(200) + 1 = 15.1, so row and column 15
    # what the spacing decides: how many neurons get more than a tenth of the largest amplitude
    assert (np.sum(middle[:p.N_E] > 0.1), np.sum(middle[p.N_E:] > 0.1)) == (5, 1)
    scaled = reach(Stimulation(1 / 20, "middle", "phase"))
    assert np.sum(scaled[:p.N_E] > 0.1) == p.N_E


def test_mean_rate_and_spectrum():
    n = 100_000
    t = np.arange(125, n, 500)  # every 50 ms: 20 Hz
    spikes = np.array([(x, i) for x in t for i in range(p.N_E, N)])
    assert a.mean_rate(spikes, "I", n) == pytest.approx(20.0)
    assert a.mean_rate(spikes, "E", n) == 0.0
    f, power = a.spectrum(spikes, "I", n)
    assert a.peak_hz(f, power) % 20 == pytest.approx(0.0)
    assert a.order_parameter(spikes, "I", n) == pytest.approx(1.0)
    assert np.isnan(a.order_parameter(spikes, "E", n))
    rng = np.random.default_rng(0)
    mixed = np.array([(x + rng.integers(500), i) for i in range(p.N_E, N) for x in [0]] )
    spread = np.concatenate([np.stack([mixed[:, 0] + 500 * k, mixed[:, 1]], 1) for k in range(150)])
    assert a.order_parameter(spread[np.argsort(spread[:, 0])], "I", n) < 0.3


def test_plant_interface():
    plant = OlumuyiwaPlant(300.0, STIM, LIMITS, 3)
    assert isinstance(plant, Plant)
    assert plant.reset().latest("i_rate") is None
    off = plant.step(CYCLE_S, StimCommand(on=False))
    assert len(off.pulses) == 0 and off.observation.latest("i_rate") > 0
    on = plant.step(2 * CYCLE_S, StimCommand(25.0, -50.0, on=True))
    assert len(on.pulses) == 250 and np.all(on.pulses.amplitude == -50.0)
    assert on.pulses.times_s[0] == pytest.approx(6.0) and on.pulses.times_s[125] == pytest.approx(12.0)
    assert len(on.observation.values["e_rate"]) == 2 and on.observation.t_end_s == pytest.approx(18.0)
    with pytest.raises(ValueError):
        plant.step(1.0, StimCommand())
    again = plant.reset()
    assert again.t_end_s == 0 and plant.step(CYCLE_S, StimCommand(on=False)).observation.values["i_rate"] == \
        off.observation.values["i_rate"]


def test_open_settings_have_no_default():
    with pytest.raises(TypeError):
        Stimulation()
    with pytest.raises(ValueError):
        Stimulation(0.0, "middle", "phase")
