"""The code against the paper's equations, tables and printed set-up. Wiring checks on a small or
short network: none of them compares a result with the paper's."""
import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.parkinsons.ahmadipour2026 import (
    DD_HEALTHY, SIGNALS, Ahmadipour2026Plant, Network, NetworkParams, Numerics, PlantConfig, synapse_response,
)
from plants.parkinsons.ahmadipour2026 import analysis as an
from plants.parkinsons.ahmadipour2026.model import _step_adex, _step_fsn, _step_quad, _wire, derivatives
from plants.parkinsons.ahmadipour2026.params import CELLS, POPS, PROJECTIONS, SIZES, STP, d2_rate_factor

SMALL = NetworkParams(scale=0.05)
STN, TI, TA = (POPS.index(p) for p in ("STN", "GPe-TI", "GPe-TA"))


def test_tables_as_printed():
    assert sum(SIZES.values()) == 13872
    assert len(PROJECTIONS) == 19
    # column sums of Table 2 and 3, added up by hand from the printed tables
    assert sum(c.C for c in CELLS.values()) == pytest.approx(270.4)
    assert sum(c.E_L for c in CELLS.values()) == pytest.approx(-428.6)
    assert sum(c.b for c in CELLS.values()) == pytest.approx(333.05)
    assert sum(c.rate_ext for c in CELLS.values()) == pytest.approx(4.56)
    assert sum(q.w for q in PROJECTIONS) == pytest.approx(22.20)
    assert sum(q.p for q in PROJECTIONS) == pytest.approx(0.8094)
    assert d2_rate_factor(0.5) == pytest.approx(0.9)
    assert NetworkParams(dd=DD_HEALTHY).rate_ext("D2") == pytest.approx(1.08 * 0.7998)


def test_alterations_scale_table_5_rows():
    q = {(p.pre, p.post): p for p in NetworkParams(dd=0.3, phi=-0.4).projections()}
    assert q["FSN", "FSN"].w == pytest.approx(0.50 * (1 + 1.27 * 0.4))
    assert q["FSN", "D2"].p == pytest.approx(0.0262 * 1.36) and q["FSN", "D2"].w == pytest.approx(4.80)
    assert q["D1", "D2"].p == pytest.approx(0.0140 * 0.648) and q["D1", "D2"].w == pytest.approx(0.30 * 0.648)
    assert q["STN", "GPe-TI"].w == pytest.approx(0.42 * 1.18)
    assert q["GPe-TI", "STN"].w == pytest.approx(0.08 * 1.096)
    assert q["FSN", "D1"] == PROJECTIONS[5]           # not in Table 5


@pytest.mark.parametrize("pop", POPS)
def test_compiled_step_is_rk4_of_the_equations(pop):
    c, h = CELLS[pop], 0.04
    rng = np.random.default_rng(3)
    n = 200
    v = rng.uniform(-75, min(-30, c.V_th + 4 * c.delta_T if c.model == "adex" else 0), n)
    w, ge, gi, gr = rng.uniform(-50, 50, n), rng.uniform(0, 8, n), rng.uniform(0, 8, n), rng.uniform(0, 8, n)
    if pop != "GPe-TI":
        gr[:] = 0

    def f(y):
        dv, dw = derivatives(pop, *y)
        return np.array([dv, dw, -y[2] / c.tau_ex, -y[3] / c.tau_in, -y[4] / c.tau_rec])

    y = np.array([v, w, ge, gi, gr])
    k1 = f(y)
    k2 = f(y + h / 2 * k1)
    k3 = f(y + h / 2 * k2)
    k4 = f(y + h * k3)
    want = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    eh, ih, rh = (np.exp(-h / 2 / t) for t in (c.tau_ex, c.tau_in, c.tau_rec))
    common = (h, c.C, c.E_L, c.E_in, c.V_th, c.I_e, c.a, c.tau_w, c.V_peak)
    if c.model == "adex":
        _step_adex(v, w, ge, gi, gr, *common, c.g_L, c.delta_T, eh, ih, rh)
    elif c.model == "quad":
        _step_quad(v, w, ge, gi, *common, c.k, eh, ih)
    else:
        _step_fsn(v, w, ge, gi, *common, c.k, c.V_b, eh, ih)
    for got, ref in zip((v, w, ge, gi, gr), want):
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)


def test_wiring_is_bernoulli_without_self_connections():
    rng = np.random.default_rng(0)
    ptr, tgt = _wire(rng, 400, 300, 0.07, False)
    assert ptr[0] == 0 and ptr[-1] == len(tgt)
    assert abs(len(tgt) - 8400) < 5 * np.sqrt(8400 * 0.93)
    into = np.bincount(tgt, minlength=300)
    assert into.std() == pytest.approx(np.sqrt(400 * 0.07 * 0.93), rel=0.2)       # not a fixed in-degree
    ptr, tgt = _wire(rng, 300, 300, 0.2, True)
    for i in range(300):
        row = tgt[ptr[i]:ptr[i + 1]]
        assert i not in row and (np.diff(row) > 0).all()
    assert len(_wire(rng, 50, 50, 0.0, False)[1]) == 0
    assert len(_wire(rng, 50, 40, 1.0, False)[1]) == 2000


def test_delays_on_the_grid():
    n = Numerics()
    assert [n.delay_steps(d) for d in (1.0, 1.7, 1.8, 2.0, 7.0)] == [25, 43, 45, 50, 175]


def test_a_spike_arrives_after_its_delay_with_its_weight():
    """One STN axon pulsed once: only its GPe targets' excitation jumps, 2 ms later, by w D F = w."""
    params = NetworkParams(scale=0.2)
    net = Network(params, Numerics(), 1)
    ext = net._cells.ext
    ext[:] = 0                                # no external input
    net.state.v[:] = -75.0                    # and nobody near threshold
    axon = int(np.flatnonzero(net.rank == 0)[0])
    pulse = np.zeros(50, bool)
    pulse[0] = True                           # leaves at the end of step 0, i.e. 0.04 ms
    net.state.w[:] = 1000.0
    net.advance(2, pulse, fraction=1 / net.sizes[STN])
    off = net._cells.off
    assert net.state.ge.max() == 0.0          # 2.0 ms simulated, due at 2.04
    net.advance(1)
    ge = net.state.ge
    decay = np.exp(-(3.0 - 2.04) / 10.0)      # both GPe populations: tau_ex 10 ms
    for row, pop, w in ((17, TA, 0.13), (18, TI, 0.42)):
        ptr, tgt = net.out_targets(row)
        hit = np.zeros(net.sizes[pop])
        hit[tgt[ptr[axon]:ptr[axon + 1]]] = w / params.scale * decay
        np.testing.assert_allclose(ge[off[pop]:off[pop + 1]], hit, atol=1e-12)
        assert hit.any()
    assert ge[:off[TA]].max() == 0 and ge[off[STN]:].max() == 0


def test_stp_types_are_dealt_evenly_and_only_to_plastic_projections():
    net = Network(NetworkParams(stp_onto=("GPe-TI",)), Numerics(), 2)
    w = net._wiring
    assert list(np.flatnonzero(w.plastic)) == [18]
    lo = w.ptr[w.start[18]]
    share = np.bincount(w.stype[lo:], minlength=3) / (len(w.tgt) - lo)
    np.testing.assert_allclose(share, 1 / 3, atol=0.02)
    only = Network(NetworkParams(scale=0.05, stp_types=("depression",)), Numerics(), 2)._wiring
    assert set(only.stype[only.ptr[only.start[17]]:]) == {1}


@pytest.mark.parametrize("kind", STP)
def test_plastic_synapse_solves_eq_7(kind):
    """Against a fine Euler integration of Eq. 7, with the delta terms as jumps."""
    s, dt = STP[kind], 0.001
    F = D = 1.0
    seen = []
    for i in range(35001):
        if i % 7000 == 0:
            seen.append((F, D))
            F += F * (s.inc_F - 1) * (s.F_bound - F) / (s.F_bound - 1)
            D += D * (s.inc_D - 1)
        F += dt * (1 - F) / s.tau_F
        D += dt * (1 - D) / s.tau_D
    r = synapse_response(kind, 7.0 * np.arange(6), 0.42, 10.0)
    np.testing.assert_allclose(np.column_stack([r["F"], r["D"]]), seen, rtol=1e-4)
    assert r["g_peak"][0] == pytest.approx(0.42)      # the first pulse finds a rested synapse
    after = synapse_response(kind, 7.0 * np.arange(2), 0.42, 10.0, "after")
    assert after["FD"][0] == pytest.approx(s.inc_F * s.inc_D)


def test_same_seed_same_run_and_splitting_a_run_changes_nothing():
    a, b = (Network(SMALL, Numerics(), 5) for _ in range(2))
    pulse = np.arange(150 * 25) % 175 == 0
    x = a.advance(150, pulse, 0.4)
    y = np.concatenate([b.advance(70, pulse[:70 * 25], 0.4), b.advance(80, pulse[70 * 25:], 0.4)])
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(a.state.v, b.state.v)
    assert x.sum() > 0
    assert not np.array_equal(x, Network(SMALL, Numerics(), 6).advance(150, pulse, 0.4))


def test_external_input_has_the_printed_rate_and_ignores_stimulation():
    """The mean excitation of cells without STN input is w rate tau_ex (Table 2 and 3)."""
    net = Network(NetworkParams(scale=0.2), Numerics(), 0)
    net.state.w[:] = 1e6                      # hold every cell far below threshold: input only
    net._cells.tw[:] = 1e12
    net._cells.C[:] = 1e12
    net.advance(100)
    seen = np.zeros(len(net.state.ge))
    for _ in range(100):
        net.advance(2)
        seen += net.state.ge / 100
    off = net._cells.off
    for i, p in enumerate(POPS):
        c = CELLS[p]
        want = c.w_ext * net.params.rate_ext(p) * c.tau_ex
        assert seen[off[i]:off[i + 1]].mean() == pytest.approx(want, rel=0.05), p


def test_stimulated_axons_carry_pulses_instead_of_spikes():
    """At fraction 1 the STN's own spikes reach nobody: without pulses the GPe gets no excitation
    beyond the external input, whatever the STN cells do."""
    net = Network(SMALL, Numerics(), 1)
    net._cells.ext[[TA, TI]] = 0
    c = net.advance(100, None, 1.0)
    assert c[:, STN].sum() > 0
    off = net._cells.off
    assert net.state.ge[off[TA]:off[STN]].max() == 0
    c = net.advance(100, None, 0.0)
    assert net.state.ge[off[TA]:off[STN]].max() > 0


def test_recruitment_is_nested():
    net = Network(NetworkParams(scale=0.3), Numerics(), 4)
    at = [set(np.flatnonzero(net.rank < net.stim_count(f))) for f in (0.02, 0.2, 0.4)]
    assert at[0] < at[1] < at[2]
    assert len(at[2]) == round(0.4 * net.sizes[STN])


# ---------------------------------------------------------------- the plant


def _plant(**kw):
    return Ahmadipour2026Plant(PlantConfig(network=SMALL, **kw), seed=2)


def test_plant_interface():
    p = _plant()
    assert isinstance(p, Plant)
    r = p.step(0.05, StimCommand())
    assert len(r.pulses) == 0 and set(r.observation.values) == set(SIGNALS.values())
    assert all(len(v) == 50 for v in r.observation.values.values())
    r = p.step(0.05, StimCommand(on=True, amplitude=0.4))
    np.testing.assert_allclose(r.pulses.times_s, 0.05 + 0.007 * np.arange(8), atol=1e-9)
    np.testing.assert_allclose(r.observation.values["stn_rate"], p.counts()["STN"][50:] * 1000 / p.net.sizes[STN])
    with pytest.raises(StimCommandError):
        p.step(0.05, StimCommand(amplitude=1.5))
    with pytest.raises(StimCommandError):
        p.step(0.05, StimCommand(pulse_width_ms=0.1))
    with pytest.raises(ValueError):
        p.step(0.0105, StimCommand())
    first = p.counts()["D2"].copy()
    p.reset()
    p.step(0.05, StimCommand())
    p.step(0.05, StimCommand(on=True, amplitude=0.4))
    np.testing.assert_array_equal(first, p.counts()["D2"])


def test_pulse_times_across_steps_and_frequency_changes():
    p = _plant()
    on = StimCommand(on=True, amplitude=0.1, frequency_hz=130.0)
    t = np.concatenate([p.step(0.01, on).pulses.times_s for _ in range(20)])
    want = np.arange(26) / 130.0
    assert len(t) == 26 and (np.abs(t - want) <= 0.04e-3 + 1e-9).all()
    more = p.step(0.05, StimCommand(frequency_hz=60.0)).pulses.times_s
    assert more[0] == pytest.approx(25 / 130 + 1 / 60, abs=1e-4)      # counted from the last pulse
    off = p.step(0.05, StimCommand(on=False))
    assert len(off.pulses) == 0
    assert p.step(0.01, StimCommand(on=True)).pulses.times_s[0] == pytest.approx(0.3)


def test_poisson_patterns():
    p = _plant(pattern="poisson")
    t = np.concatenate([p.step(1.0, StimCommand(on=True, amplitude=0.1)).pulses.times_s for _ in range(3)])
    assert abs(len(t) - 3000 / 7) < 5 * np.sqrt(3000 / 7)
    assert np.std(np.diff(t)) / np.mean(np.diff(t)) == pytest.approx(1.0, abs=0.2)
    q = _plant(pattern="poisson-independent")
    q.step(0.2, StimCommand(on=True, amplitude=1.0))
    assert np.isfinite(q.net.state.v).all()


# ---------------------------------------------------------------- the measures


def test_measures_on_known_signals():
    t = np.arange(4000) / 1000.0
    n, rng = 400, np.random.default_rng(0)
    flat = rng.binomial(n, 0.015, (40, 4000))
    # independent binomial draws have no corrected power, in either band
    for band in (an.BETA, an.GAMMA):
        got = np.mean([an.band_power(x, n, band) for x in flat])
        assert abs(got) < 0.05 * an.binomial_level(flat[0], n)
    tone = 6 + 2 * np.sin(2 * np.pi * 20 * t)
    f, p = an.psd(tone)
    assert np.trapezoid(p, f) == pytest.approx(2.0, rel=0.01)                      # amplitude 2: variance 2
    assert an.band_power(tone, n, an.BETA, corrected=False) == pytest.approx(2 / 18, rel=0.01)
    assert an.normalized_band_power(tone, an.BETA) == pytest.approx(1 / 18, rel=0.01)
    assert an.mean_frequency(tone) == pytest.approx(20, abs=0.05)
    assert an.rate_hz(tone, n) == pytest.approx(15, rel=0.01)
    lag = 6 + np.sin(2 * np.pi * 20 * t - 1.0)
    assert an.plv(tone, lag) > 0.99
    assert an.plv(flat[0], flat[1]) < 0.4


def test_threshold():
    f = [0.0, 0.1, 0.2, 0.3, 0.4]
    assert an.threshold(f, [9, 5, 3, 2, 1], 3) == 0.2
    assert an.threshold(f, [9, 2, 5, 2, 1], 3) == 0.3                              # must hold above it too
    assert np.isnan(an.threshold(f, [9, 2, 1, 1, 4], 3))
    assert an.threshold(f[::-1], [1, 2, 3, 5, 9], 3) == 0.2


# ---------------------------------------------------------------- cost


@pytest.mark.parametrize("scale, bins", [(0.1, 400), (1.0, 500)])
def test_cost(scale, bins):
    """Prints seconds of one thread per simulated second (`pytest -s`); a tenth of the network first."""
    import time
    net = Network(NetworkParams(scale=scale), Numerics(), 0)
    net.advance(1)                                        # compile
    t = time.process_time()
    counts = net.advance(bins)
    cost = (time.process_time() - t) / bins * 1000
    print(f"\ncost: scale {scale:g}, {net.n_synapses} synapses, {cost:.2f} CPU s per simulated s")
    assert np.isfinite(net.state.v).all() and counts.sum() > 0
    if scale == 1.0:
        expected = sum(SIZES[q.pre] * SIZES[q.post] * q.p for q in PROJECTIONS)
        assert net.n_synapses == pytest.approx(expected, rel=0.01)
