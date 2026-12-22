"""The shared-interface wrapper adds nothing to the network it drives (controlled.py)."""
import numpy as np
import pytest

from adapters import Adapter, Plant, StimCommand, StimCommandError
from controllers.parkinsons.baselines import ContinuousDBS, NoStim

from ..analysis import band_power, population_spectrum
from ..controlled import SIGNAL, ControlledPlant
from ..network import build


def test_same_network_same_measure():
    """Stepped through the interface, or run in one go: the same power and the same pulses."""
    plant = ControlledPlant({"state": "pd"}, seed=3)
    assert isinstance(plant, Plant)
    first = plant.reset()
    assert first.t_end_s == 0.0 and len(first.values[SIGNAL]) == 1
    out = [plant.step(0.2, StimCommand()), plant.step(0.5, StimCommand(on=True)),
           plant.step(0.5, StimCommand(frequency_hz=20.0))]
    net, parts, onsets = build({"state": "pd"}, 3), [], []
    for ms, hz in ((1500.0, 0.0), (200.0, 0.0), (500.0, 130.0), (500.0, 20.0)):
        t = net.t_ms + np.arange(round(ms / net.dt)) * net.dt
        parts.append(net.step(ms, {"dbs": {"freq_hz": hz}}))
        on = net.dbs.current(t, net.dt)[:, 0] > 0  # the current the network injected
        onsets.append(t[on & ~np.r_[False, on[:-1]]])
    gpi = {k: np.concatenate([p["spikes"]["gpi"][k] for p in parts]) for k in ("t", "net", "cell")}
    got = np.concatenate([r.observation.values[SIGNAL] for r in out])
    ends = 1500.0 + 100.0 * np.arange(1, 13)
    want = [band_power(*population_spectrum(gpi, 1, t - 1000.0, t))[0] for t in ends]
    np.testing.assert_allclose(got, want, rtol=1e-9)
    assert out[-1].observation.t_end_s == pytest.approx(1.2)
    # the pulses reported are the ones injected, to one time step of the network
    assert [len(r.pulses) for r in out[:2]] == [0, 65]
    assert out[2].pulses.times_s[0] == pytest.approx(0.7)  # due as the frequency changes, so delivered
    for r, injected in zip(out, onsets[1:]):
        np.testing.assert_allclose(r.pulses.times_s * 1000.0 + 1500.0, injected, atol=net.dt * 1.01)
    assert set(out[2].pulses.amplitude) == {300.0} and set(out[2].pulses.pulse_width_ms) == {0.3}


def test_seeded_and_paired_with_our_controllers():
    plant = ControlledPlant({"state": "pd"}, seed=0)
    a, b = (Adapter(NoStim(0.1), plant).run(0.3, seed=1).signal(SIGNAL) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    trace = Adapter(ContinuousDBS(130.0, control_period_s=0.1), plant).run(0.3, seed=1)
    assert len(trace.pulses()) == 39


def test_refusals():
    with pytest.raises(ValueError, match="one network"):
        ControlledPlant({"n_networks": 2})
    plant = ControlledPlant({"state": "pd"}, seed=0)
    plant.reset()
    with pytest.raises(StimCommandError):
        plant.step(0.1, StimCommand(frequency_hz=1000.0))
    with pytest.raises(ValueError, match="whole number"):
        plant.step(0.05, StimCommand())
