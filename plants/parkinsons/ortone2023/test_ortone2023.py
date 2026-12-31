"""Unit tests: equations, wiring, timing, measures, interface. Nothing here is a result of the paper's network."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from adapters.interface import Plant, StimCommand, StimCommandError, StimLimits, StimState

from . import analysis as a
from . import params as p
from .controlled import OrtonePlant
from .model import Layout, Link, Network, Population, draw_link, full_model, simulate, two_loop_model
from .params import Readings

RATES = {"D2*": 0.3, "GPTI*": 0.4, "STN*": 0.2}  # made up, for the wiring only


def quiet(name, **changes):
    return replace(p.CELLS[name], nu_ext=0.0, **changes)


def tiny(layout: Layout, by=20) -> Layout:
    """The same layout with `by` times fewer cells and more links, to keep the inputs per cell."""
    return Layout(tuple(replace(q, size=q.size // by) for q in layout.populations),
                  tuple(replace(k, probability=min(0.9, k.probability * by)) for k in layout.links))


def test_table_sizes():
    layout = full_model()
    assert layout.n_cells == 13_872
    assert len(layout.links) == 19 and sum(k.excitatory for k in layout.links) == 2


@pytest.mark.parametrize("name,readings", [(k, Readings()) for k in p.CELLS] + [("FSN", Readings(fsn_w="above"))])
def test_cell_follows_the_printed_equations(name, readings):
    """Free run with decaying conductances, against an accurate solver written out separately from section 1.2."""
    c, g0, i_e = quiet(name, I_e=0.0), (0.4, 1.0), -20.0
    net = Network(Layout((Population("x", 1, replace(c, I_e=i_e)),), ()), 0, readings=readings)
    v0 = c.E_L + 3.0
    net.state[:, 0] = v0, 1.5, *g0

    def rhs(t, y):
        v, w, ge, gi = y
        i = -ge * (v - c.E_ex) - gi * (v - c.E_in) - w + i_e
        if name in ("STN", "GPTI", "GPTA"):
            i += -c.g_L * (v - c.E_L) + c.g_L * c.DT * np.exp((v - c.V_th) / c.DT)
        else:
            i += c.k * (v - c.E_L) * (v - c.V_th)
        if name == "FSN":
            below = v < c.V_b if readings.fsn_w == "printed" else v > c.V_b
            dw = -w + (c.a * (v - c.V_b) ** 3 if below else 0.0)
        else:
            dw = -w + c.a * (v - c.E_L)
        return i / c.C, dw / c.tau_w, -ge / c.tau_ex, -gi / c.tau_in

    ms = 6
    net.advance(ms * 10)
    exact = solve_ivp(rhs, (0, ms), (v0, 1.5, *g0), rtol=1e-10, atol=1e-10, events=lambda t, y: y[0]).y[:, -1]
    assert exact[0] < c.V_peak  # no spike in this stretch
    np.testing.assert_allclose(net.state[:, 0], exact, rtol=2e-4, atol=2e-3)


@pytest.mark.parametrize("name", list(p.CELLS))
def test_spike_resets_and_adapts(name):
    c = quiet(name)
    net = Network(Layout((Population("x", 1, c),), ()), 0)
    net.state[:, 0] = c.V_peak - 1e-6, 0.0, 0.0, 0.0
    total, _ = net.advance(1)
    assert total[0, 0] == 1
    assert net.state[0, 0] == c.V_reset
    assert c.b - 60 <= net.state[1, 0] <= c.b + 60  # b plus what one step of the w equation adds


def test_overflow_is_a_spike_not_a_nan():
    net = Network(Layout((Population("x", 1, quiet("GPTI", I_e=5e4)),), ()), 0)
    total, _ = net.advance(50)
    assert total.sum() > 0 and np.isfinite(net.state).all()


def test_spike_arrives_one_delay_later():
    pops = (Population("a", 1, quiet("STN", I_e=0.0)), Population("b", 1, quiet("GPTI", I_e=0.0)))
    net = Network(Layout(pops, (Link("a", "b", 0.999999, 2.0, 0.42, True),)), 3)
    assert len(net.links[0][2]) == 1
    net.state[0, 0] = p.CELLS["STN"].V_peak
    seen = []
    for _ in range(30):
        net.advance(1)
        seen.append(net.state[2, 1])
    # fired in step 0, which ends at 0.1 ms; 2 ms later is the start of step 21
    assert np.flatnonzero(seen)[0] == 21
    assert seen[21] == pytest.approx(0.42 * np.exp(-0.1 / 10.0), rel=1e-6)


def test_wiring_counts():
    rng = np.random.default_rng(1)
    indptr, targets = draw_link(rng, 2000, 1500, 0.05, False)
    out = np.diff(indptr)
    assert out.mean() == pytest.approx(75, abs=1) and out.var() == pytest.approx(75 * 0.95, rel=0.15)
    assert np.bincount(targets, minlength=1500).var() == pytest.approx(100 * 0.95, rel=0.15)
    assert all(len(set(targets[i:j])) == j - i for i, j in zip(indptr[:-1], indptr[1:]))
    indptr, targets = draw_link(rng, 400, 400, 0.5, True)
    assert not any(s in targets[indptr[s]: indptr[s + 1]] for s in range(400))


def test_full_size_network_matches_table_3():
    net = Network(full_model(), 900)
    sizes = {q.name: q.size for q in net.layout.populations}
    for k, _, targets in net.links:
        mean = k.probability * sizes[k.source] * sizes[k.target]
        assert abs(len(targets) - mean) < 5 * np.sqrt(mean) + 0.001 * mean


def test_outside_drive():
    """Mean and variance of the conductance under Poisson pulses (Campbell), and the spread of weights."""
    c = replace(p.CELLS["GPTA"], I_e=-1e4, g_L=100.0)  # held far below threshold
    net = Network(Layout((Population("x", 4000, c),), ()), 5)
    assert net.w_ext.min() >= 0.10 and net.w_ext.max() <= 0.20 and np.ptp(net.w_ext) > 0.099
    assert np.ptp(Network(Layout((Population("x", 4000, c),), ()), 5, readings=Readings(ext_spread="full")).w_ext) < 0.0501
    net.advance(1000)
    seen = []
    for _ in range(40):
        net.advance(200)
        seen.append((net.state[2].mean(), net.state[2].var()))
    mean, var = np.mean(seen, axis=0)
    load, w2 = 0.17 * 10.0, 0.1**2 / 12  # pulses per decay time; variance of the weights
    assert mean == pytest.approx(0.15 * load, rel=0.02)
    assert var == pytest.approx((0.15**2 + w2) * load / 2 + load**2 * w2, rel=0.04)  # across cells, so shared or clumped pulses fail


def test_motor_fifth():
    c = quiet("GPTA", I_e=-1e4, g_L=100.0)
    layout = Layout((Population("x", 1000, replace(c, nu_ext=2.0)),), ())
    net = Network(layout, 1, motor_scale={"x": 0.0}, ext_scale={"x": 0.5})
    net.advance(500)
    assert (net.state[2][::5] == 0).all() and (np.delete(net.state[2], np.s_[::5]) > 0).all()


def test_scale_keeps_inputs_per_cell():
    one, eight = full_model(), full_model(n=8)
    assert eight.n_cells == 8 * one.n_cells and eight.recorded("STN") == 408
    for a_, b_ in zip(one.links, eight.links):
        assert b_.probability * 8 == pytest.approx(a_.probability)


def test_dopamine_only_moves_d2():
    base, low = full_model(), full_model(0.9)
    changed = [x.name for x, y in zip(base.populations, low.populations) if x != y]
    assert changed == ["D2"] and low.populations[1].cell.nu_ext == pytest.approx(0.9 * 1.083)


def test_two_loops_need_the_helper_rates():
    with pytest.raises(ValueError, match="didn't find"):
        two_loop_model({}, 0.0)
    with pytest.raises(ValueError, match="didn't find"):
        two_loop_model({"D2*": None, "GPTI*": 1.0, "STN*": 1.0}, 0.0)


@pytest.mark.parametrize("eps", [0.0, 0.25, 0.75, 1.0])
def test_two_loops_keep_the_number_of_inputs(eps):
    layout = two_loop_model(RATES, eps)
    size = {q.name: q.size for q in layout.populations}
    into = {}
    for k in layout.links:
        kind = (k.source.rstrip("*").split("-")[0], k.target)
        into[kind] = into.get(kind, 0.0) + k.probability * size[k.source]
    full = {(k.source, k.target): k.probability * p.SIZES[k.source] for k in p.LINKS}
    for half in ("GPTI-A", "GPTI-B"):
        assert into[("D2", half)] == pytest.approx(full[("D2", "GPTI")])
        assert into[("STN", half)] == pytest.approx(full[("STN", "GPTI")])
    assert into[("GPTI", "FSN")] == pytest.approx(full[("GPTI", "FSN")])
    assert into[("GPTI", "STN")] == pytest.approx(full[("GPTI", "STN")])
    if eps == 0.0:
        loops = ({"STN", "GPTI-A"}, {"FSN", "D2", "GPTI-B"})
        assert all(k.source.endswith("*") or any({k.source, k.target} <= x for x in loops) for k in layout.links)


def test_two_loops_dopamine_and_table_a():
    cells = {q.name: q.cell for q in two_loop_model(RATES, 0.5, dopamine=1.1).populations}
    assert cells["D2*"].nu_ext == pytest.approx(0.33) and cells["GPTI*"].nu_ext == 0.4
    assert (cells["D2"].I_e, cells["D2*"].I_e, cells["GPTI-B"].I_e, cells["FSN"].nu_ext) == (-92.0, -136.0, -160.0, 0.787)


def test_same_seed_same_run():
    runs = [simulate(Network(tiny(full_model()), s), 300, 50) for s in (4, 4, 5)]
    assert all((runs[0].total[k] == runs[1].total[k]).all() for k in p.SIZES)
    assert any((runs[0].total[k] != runs[2].total[k]).any() for k in p.SIZES)


def test_measures():
    rng = np.random.default_rng(0)
    t = np.arange(10_000) / 1000.0
    f, power = a.spectrum(5 + np.sin(2 * np.pi * 13.0 * t))
    assert a.mean_frequency(f, power) == pytest.approx(13.0, abs=0.05) and a.peak_frequency(f, power) == 13.0
    assert a.mean_psd(f, power) * 16 == pytest.approx(0.5, rel=0.03)  # the sine's variance
    assert a.mean_frequency(f, np.ones_like(f)) == pytest.approx(16.0)
    flat = rng.binomial(408, 0.018, 200_000) * 1000.0 / 408
    expected = 2 * 0.018 * 0.982 / 408 * 1000.0
    assert a.mean_psd(*a.spectrum(flat)) == pytest.approx(expected, rel=0.1)
    assert a.bias(18.0, 408, 10_000, rng) == pytest.approx(expected, rel=0.1)


LIMITS = StimLimits(frequency_hz=(1.0, 200.0), amplitude=(0.0, 1e5), amplitude_units="pA", pulse_width_ms=(0.1, 1.0), on_off=True)
OFF = StimState(100.0, 1e5, 0.3, False)


def test_plant_interface():
    make = lambda: OrtonePlant(tiny(full_model()), LIMITS, OFF, seed=2, warmup_ms=20)  # noqa: E731
    plant, whole = make(), make()
    assert isinstance(plant, Plant)
    parts = [plant.step(0.010, StimCommand(on=on)) for on in (False, True, True)]
    off = whole.step(0.010, StimCommand())
    np.testing.assert_array_equal(off.observation.values["STN_rate"], parts[0].observation.values["STN_rate"])
    on = whole.step(0.020, StimCommand(on=True))
    np.testing.assert_array_equal(on.observation.values["STN_rate"],
                                  np.concatenate([x.observation.values["STN_rate"] for x in parts[1:]]))
    assert len(on.pulses) == 2 and on.observation.values["STN_rate"][0] > 100  # a huge pulse fires STN cells
    first = plant.reset()
    assert first.t_end_s == 0 and len(first.values["STN_rate"]) == 0
    with pytest.raises(StimCommandError):
        plant.step(0.01, StimCommand(pulse_width_ms=0.25))
    with pytest.raises(ValueError):
        plant.step(0.00015, StimCommand())


def test_readings_are_checked():
    with pytest.raises(ValueError):
        Readings(initial="random")
