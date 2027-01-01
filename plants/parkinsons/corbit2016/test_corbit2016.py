"""Checks of the parts on small cases worked out by hand. Nothing here is a result."""
import numpy as np
import pytest

from plants.parkinsons.corbit2016.measures import spike_synchrony, synchronous_spikes
from plants.parkinsons.corbit2016.params import GPE_TO_MSN, INPUTS, N_CELLS
from plants.parkinsons.corbit2016.parts import (excitatory_current, gate_rate, input_noise, oscillating_g_ex,
                                                synaptic_current, wire)

# (receiving, sending): inputs per receiving cell
IN_DEGREE = {("FSI", "FSI"): 5, ("FSI", "GPe"): 3, ("GPe", "GPe"): 2, ("GPe", "MSN"): 15, ("MSN", "FSI"): 3,
             ("MSN", "MSN"): 14}


@pytest.mark.parametrize("allow_self", [True, False])
@pytest.mark.parametrize("depleted", [True, False])
def test_wiring_has_equal_in_degree(allow_self, depleted):
    wiring = wire(np.random.default_rng(0), allow_self=allow_self, depleted=depleted)
    expected = IN_DEGREE | ({("MSN", "FSI"): 6} if depleted else {})
    assert wiring.keys() == expected.keys()
    for (post, pre), matrix in wiring.items():
        assert matrix.shape == (N_CELLS[post], N_CELLS[pre])
        assert (matrix.sum(axis=1) == expected[post, pre]).all()
        if pre == post and not allow_self:
            assert not matrix.diagonal().any()


def test_wiring_seed_and_optional_projection():
    a, b, c = (wire(np.random.default_rng(s), allow_self=False, gpe_to_msn=True) for s in (1, 1, 2))
    assert all((a[k] == b[k]).all() for k in a)
    assert any((a[k] != c[k]).any() for k in a)
    assert (a["MSN", "GPe"].sum(axis=1) == 3).all()
    with pytest.raises(TypeError):
        wire(np.random.default_rng(0))  # allow_self has to be chosen


def test_same_seed_healthy_and_depleted():
    a, b = (wire(np.random.default_rng(1), allow_self=False, depleted=d) for d in (False, True))
    assert {k for k in a if (a[k] != b[k]).any()} == {("MSN", "FSI"), ("MSN", "MSN")}


def test_what_depletion_changes():
    synapses = {(post, pre): syn for post, row in INPUTS.items() for pre, syn in row.items()}
    changed = {k for k, s in synapses.items() if s.in_degree(N_CELLS[k[1]], True) != s.in_degree(N_CELLS[k[1]])}
    assert changed == {("MSN", "FSI")}
    assert all(s.conductance(True) == s.conductance() for s in synapses.values())
    assert (GPE_TO_MSN.conductance(), GPE_TO_MSN.conductance(True)) == (0.003, 0.01)


def test_in_degree_refuses_a_fraction():
    with pytest.raises(ValueError):
        INPUTS["FSI"]["GPe"].in_degree(10)


def test_synapse_equations():
    syn = INPUTS["FSI"]["GPe"]
    assert gate_rate(2 / 2.23, 1.0, syn) == pytest.approx(0)  # held open: s settles at a/(a+b)
    assert gate_rate(0.5, 0.0, syn) == pytest.approx(-0.115)  # closed: decays at b
    assert synaptic_current(0.5, -60.0, syn) == pytest.approx(1.2)  # outward above -80 mV
    assert synaptic_current(0.5, -80.0, syn) == 0
    assert excitatory_current(0.1, -60.0) == pytest.approx(-6)  # inward below 0 mV


def test_oscillating_input():
    # 25 Hz: a 40 ms period, so the peak is at 10 ms and the trough at 30 ms
    assert oscillating_g_ex([0, 10, 30, 40], 25, g_min=0.05) == pytest.approx([0.05, 0.06, 0.04, 0.05])
    assert oscillating_g_ex(0, 25, 0.05, noise=2.0) == pytest.approx(0.07)


def test_noise_has_the_density_of_eq_3():
    x = input_noise(np.random.default_rng(3), 200_000)
    for edge in (-3.0, -1.0, 0.0, 1.0, 3.0):  # integral of exp(-|x|/2)/4
        cdf = 0.5 * np.exp(edge / 2) if edge < 0 else 1 - 0.5 * np.exp(-edge / 2)
        assert np.mean(x < edge) == pytest.approx(cdf, abs=0.005)


def test_spike_synchrony():
    together = [np.array([1.0, 31.0])] * 4
    assert spike_synchrony(together, 0, 60) == pytest.approx(1)
    # two cells that alternate: the mean never changes
    assert spike_synchrony([np.array([1.0, 31.0]), np.array([16.0, 46.0])], 0, 60) == pytest.approx(0)
    # counts [1,0] and [0,0]: var of mean = 1/16, mean of vars = 1/8, no square root taken
    assert spike_synchrony([np.array([1.0]), np.array([])], 0, 30) == pytest.approx(0.5)
    # independent cells give about 1/N
    rng = np.random.default_rng(4)
    trains = [np.sort(rng.uniform(0, 300_000, 6000)) for _ in range(8)]
    assert spike_synchrony(trains, 0, 300_000) == pytest.approx(1 / 8, abs=0.01)


def test_spike_synchrony_window():
    # spikes before the start, in the dropped partial bin and on the final edge don't count
    inside = [np.array([1.0]), np.array([])]
    extra = [np.array([-5.0, 1.0, 30.0, 33.0]), np.array([30.0])]
    assert spike_synchrony(extra, 0, 35) == spike_synchrony(inside, 0, 30)
    assert np.isnan(spike_synchrony([np.array([])] * 2, 0, 60))
    with pytest.raises(ValueError):
        spike_synchrony(inside, 0, 20)


def test_synchronous_spikes_counting_spikes_or_cells():
    # one other cell bursts three times near the first cell's spike
    spikes = [np.array([100.0]), np.array([95.0, 100.0, 110.0])]
    assert synchronous_spikes(spikes, count="spikes")[0].tolist() == [True]
    assert synchronous_spikes(spikes, count="cells")[0].tolist() == [False]
    # three other cells, one exactly 10 ms away; a second spike far from everything
    spikes = [np.array([100.0, 500.0]), np.array([90.0]), np.array([101.0]), np.array([110.0])]
    for count in ("spikes", "cells"):
        assert synchronous_spikes(spikes, count=count)[0].tolist() == [True, False]
        # exactly 10 ms away on a 0.1 ms grid, where rounding makes the gap a hair longer
        grid = [np.array([0.1])] + [np.array([101 * 0.1])] * 3
        assert synchronous_spikes(grid, count=count)[0].tolist() == [True]
    with pytest.raises(ValueError):
        synchronous_spikes(spikes, count="both")
