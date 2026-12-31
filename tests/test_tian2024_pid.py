"""FrequencyPID and TablePlant, on made-up values (not the paper's results)."""
import numpy as np
import pytest

from adapters.interface import Observation, SignalNeed, SignalSpec, StimCommand, StimCommandError
from adapters.pairing import Adapter
from controllers.essential_tremor.tian2024 import FrequencyPID
from plants.essential_tremor.tian2024_table import TablePlant

SIGNAL = SignalNeed("emg_power", "mV^2")


def pid(**kw):
    return FrequencyPID(SIGNAL, **{**dict(target=2.0, kp=3.0, ki=4.0, kd=0.5, u0=20.0, u_min=10.0, u_max=100.0,
                                          control_period_s=30.0, error_sum="keep"), **kw})


def obs(z):
    v = np.zeros(0) if z is None else np.array([z])
    return Observation(0.0, 30.0, {"emg_power": v}, {"emg_power": SignalSpec("emg_power", "mV^2", 1 / 30)})


def test_law_by_hand():
    c = pid()
    assert c.act(obs(None)).frequency_hz == 20.0
    assert c.act(obs(7.0)).frequency_hz == pytest.approx(3 * 5 + 4 * 5 * 0.5)              # no derivative yet
    assert c.act(obs(8.0)).frequency_hz == pytest.approx(3 * 6 + 4 * 11 * 0.5 + 0.5 * 1 / 0.5)
    c.reset(0)
    assert c.act(obs(None)).frequency_hz == 20.0 and c.total == 0.0


def test_limits_and_error_sum():
    keep, hold = pid(), pid(error_sum="hold")
    for c in (keep, hold):
        assert [c.act(obs(102.0)).frequency_hz for _ in range(3)] == [100.0] * 3
        assert c.act(obs(-500.0)).frequency_hz == 10.0
    assert keep.total == pytest.approx(300 - 502) and hold.total == 0.0


def test_refuses_bad_settings():
    with pytest.raises(ValueError):
        pid(u0=5.0)
    with pytest.raises(ValueError):
        pid(error_sum="other")


def test_table_interpolates_and_refuses():
    p = TablePlant([0, 100], [10.0, 0.0], step_s=30.0)
    assert p.step(60.0, StimCommand(frequency_hz=25.0)).observation.values["emg_power"].tolist() == [7.5, 7.5]
    with pytest.raises(StimCommandError):
        p.step(30.0, StimCommand(frequency_hz=101.0))
    with pytest.raises(ValueError):
        TablePlant([0, 0], [1.0, 2.0], step_s=30.0)


def test_loop_settles_where_the_table_meets_the_target():
    trace = Adapter(pid(target=4.0, kp=1.0, ki=5.0, kd=0.0, u_max=90.0),
                    TablePlant([0, 100], [10.0, 0.0], step_s=30.0)).run(3000.0, 0)
    assert trace.records[0].stim.frequency_hz == 20.0
    assert trace.records[-1].stim.frequency_hz == pytest.approx(60.0, abs=1e-3)
