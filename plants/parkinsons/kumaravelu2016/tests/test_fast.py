"""The compiled path (fast.py) against the NumPy reference path (network._run_numpy).

Tolerance: identical spike times (same time step) and every state variable within 1e-8 in
absolute value after the run. Measured: about 5e-11 mV on recorded voltages, 5e-13 on states.
"""
import numpy as np
import pytest

from plants.parkinsons.kumaravelu2016 import build

STATE_TOL = 1e-8


@pytest.mark.parametrize("extra", [
    {},
    {"synapse_summation": "last", "stn_ca_gates": "voltage", "state": "healthy"},
])
def test_numba_matches_numpy(extra):
    cfg = {"state": "pd", "n_networks": 2, "record_v": True, "record_every_ms": 0.5, **extra}
    stim = {"dbs": {"freq_hz": [0.0, 130.0]}, "ctx": {"freq_hz": 20.0}}
    runs = {}
    for backend in ("numpy", "numba"):
        plant = build({**cfg, "backend": backend}, 5)
        first = plant.step(60.0, stim)
        second = plant.step(40.0)  # a second call: delay buffers and pulse phase carry over
        runs[backend] = (plant, first, second)
    (pa, a1, a2), (pb, b1, b2) = runs["numpy"], runs["numba"]
    for x, y in ((a1, b1), (a2, b2)):
        for pop in x["spikes"]:
            for key in ("t", "net", "cell"):
                order_x = np.lexsort((x["spikes"][pop]["cell"], x["spikes"][pop]["net"], x["spikes"][pop]["t"]))
                order_y = np.lexsort((y["spikes"][pop]["cell"], y["spikes"][pop]["net"], y["spikes"][pop]["t"]))
                np.testing.assert_array_equal(x["spikes"][pop][key][order_x], y["spikes"][pop][key][order_y])
            np.testing.assert_allclose(x["v"][pop], y["v"][pop], rtol=0, atol=STATE_TOL)
    for group in pa.st:
        for var in pa.st[group]:
            np.testing.assert_allclose(pa.st[group][var], pb.st[group][var], rtol=0, atol=STATE_TOL, err_msg=f"{group}.{var}")
    assert sum(len(a1["spikes"][p]["t"]) for p in a1["spikes"]) > 100  # the run is not trivially silent
