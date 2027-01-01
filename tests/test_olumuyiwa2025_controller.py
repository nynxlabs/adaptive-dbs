"""The signed PI controller of Olumuyiwa & Kumar 2025 (Eq. 12), and the wiring of its panels. Not a result."""
import json

import numpy as np
import pytest

import adapters.olumuyiwa2025_panels as panels
from adapters.interface import Observation
from controllers.parkinsons.olumuyiwa2025 import TwoWayPI

KW = dict(target_hz=23.31, k_c=-5.0, tau_i=2.7, dt=1.0, limits_mv=(-50.0, 50.0), frequencies_hz=(125.0, 25.0),
          control_period_s=6.0)
CONFIG = {"noise": "white", "w_ei_start": "table", "trace_jump": "a0", "spacing": 0.05, "centre": "middle",
          "width_is": "phase", "dt_cycles": 1.0, "stop_below_mv": 40.0}


def seen(rate=None, weight=None):
    values = {"i_rate": np.array([] if rate is None else [rate]), "ei_weight": np.array([] if weight is None else [weight])}
    return Observation(0.0, 6.0, values, {})


def test_law_and_direction():
    c = TwoWayPI(**KW)
    first = c.act(seen(25.31))  # e = -2
    assert first.amplitude == pytest.approx(10.0 + 10.0 / 2.7) and first.frequency_hz == 125.0 and first.on
    second = c.act(seen(20.31))  # e = 3
    assert second.amplitude == pytest.approx(-15.0 - 5.0 / 2.7) and second.frequency_hz == 25.0


def test_starts_late_and_stops_for_good():
    c = TwoWayPI(**KW, start_cycle=2, stop_below_mv=40.0)
    assert [c.act(o).on for o in (seen(), seen(50.0, 250.0), seen(50.0, 250.0), seen(50.0, 39.0), seen(50.0, 90.0))] == \
        [False, False, True, False, False]


def test_reset_term_stops_windup_and_needs_short_steps():
    held, plain = TwoWayPI(**KW, tau_r=1.0), TwoWayPI(**KW)
    for c in (held, plain):
        for _ in range(50):
            assert c.update(-30.0) == 50.0
    assert held.update(5.0) < 0 < plain.update(5.0)
    # a step of 6 tau_R: the correction overshoots more every cycle
    seconds = TwoWayPI(**{**KW, "dt": 6.0}, tau_r=1.0)
    out = [seconds.update(-30.0) for _ in range(20)]
    assert min(out) == -50.0 and max(out) == 50.0 and abs(seconds.correction) > 1e6


def test_refuses_nonsense():
    for bad in ({"k_c": 5.0}, {"limits_mv": (10.0, 50.0)}, {"dt": 0.0}):
        with pytest.raises(ValueError):
            TwoWayPI(**{**KW, **bad})


@pytest.mark.parametrize("name", ["fig3", "fig4", "fig5", "fig7", "fig8"])
def test_entry_runs(name, monkeypatch):
    monkeypatch.setattr(panels, "J_GRID", (60, 300))
    monkeypatch.setattr(panels, "TIMES", {"fig3_run_s": 2, "fig3_keep_s": 1, "fig4_run_s": 3, "fig4_keep_s": 1,
                                          "start_cycles": 1, "fig5_down_cycles": 1, "fig5_up_cycles": 1,
                                          "fig5_after_cycles": 1, "fig7_cycles": 3, "fig8_cycles": 3, "average_cycles": 2})
    out = getattr(panels, name)(CONFIG, 0)
    json.dumps(out)
    assert len(set(out["features"]["x"])) == len(out["features"]["y"])
