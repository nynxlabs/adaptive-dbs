"""Tests of the Lindahl & Hellgren Kotaleski 2016 network: the equations and tables, the wiring
and the plant interface, on small networks. None of this is a result."""
import math
from dataclasses import replace

import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.parkinsons.lindahl2016 import Lindahl2016Plant, Network, NetworkParams, Numerics, PlantConfig
from plants.parkinsons.lindahl2016 import analysis as an
from plants.parkinsons.lindahl2016 import model as M
from plants.parkinsons.lindahl2016 import params as P

SMALL = 0.02


@pytest.fixture(scope="module")
def net():
    return Network(NetworkParams(scale=SMALL), seed=1)


# ---------------------------------------------------------------- numbers from the tables


def test_sizes_add_up():
    assert sum(P.SIZES.values()) == 80000
    assert P.SIZES["TI"] / (P.SIZES["TI"] + P.SIZES["TA"]) == pytest.approx(0.75, abs=1e-3)


# ratios from the text: value at no dopamine / value at full dopamine
RATIOS = {"FSN-FSN": 2.7, "GPe-FSN": 1.6, "GPe-GPe": 2.0, "D2-TI": 2.0, "STN-GPe": 1.5, "CTX-D1": 0.14, "CTX-D2": 1.27,
          "MSN-MSN": 0.25, "N.MSN-MSN": 0.25, "TA-D1": 2.6, "TA-D2": 2.5, "D1-SNr": 0.5, "TI-STN": 1.25}


@pytest.mark.parametrize("name", RATIOS)
def test_betas_give_the_ratios_in_the_text(name):
    b = P.DOPAMINE[name][2]
    assert (1 - 0.8 * b) / (1 + 0.2 * b) == pytest.approx(RATIOS[name], rel=0.015)


def test_the_stronger_cortex_stn_option():
    p = NetworkParams(dop=0.0, beta_ctx_stn=P.BETA_CTX_STN_STRONG), NetworkParams(dop=1.0, beta_ctx_stn=P.BETA_CTX_STN_STRONG)
    for what in ("ampa", "nmda"):
        assert p[0].dopamine_factor(what, "STN") / p[1].dopamine_factor(what, "STN") == pytest.approx(2.5)


@pytest.mark.parametrize("pop,name,mv", [("TI", "E_L.GPe", 10), ("SNr", "E_L.SNr", 5), ("FSN", "v_r.FSN", 5)])
def test_rest_shifts_with_dopamine(pop, name, mv):
    high, low = (NetworkParams(dop=d).cell(pop)["v_rest"] for d in (1.0, 0.0))
    assert high - low == pytest.approx(mv, rel=0.03)
    assert NetworkParams(dop=0.0, restore=(name,)).cell(pop)["v_rest"] == P.CELLS[pop].v_rest


def test_lesion_changes_every_listed_parameter_and_restore_undoes_it():
    normal = {q.name: q for q in NetworkParams().projections()}
    for q in P.PROJECTIONS:
        assert normal[q.name] == q
    lesion = {q.name: q for q in NetworkParams(dop=0.0).projections()}
    assert lesion["D1-D1"].fan_in == 108 and lesion["D1-D1"].g == pytest.approx(0.15 * 0.296)
    assert lesion["FSN-D2"].fan_in == 19 and lesion["FSN-D1"] == normal["FSN-D1"]
    assert lesion["STN-SNr"] == normal["STN-SNr"] and lesion["TI-SNr"] == normal["TI-SNr"]
    assert NetworkParams(dop=0.0, restore=tuple(P.DOPAMINE)).projections() == NetworkParams().projections()
    p = NetworkParams(dop=0.0)
    assert p.dopamine_factor("ampa", "STN") == p.dopamine_factor("nmda", "STN") == pytest.approx(1.36)
    assert p.dopamine_factor("ampa", "D1") == 1 and p.dopamine_factor("nmda", "D2") == 1


def test_bad_names_are_refused():
    for kw in ({"restore": ("nope",)}, {"g_scale": {"TI-D1": 2}}, {"state": "awake"}, {"channels": "D2"}, {"silent": ("GPi",)}):
        with pytest.raises(ValueError):
            NetworkParams(**kw)


# ---------------------------------------------------------------- equations


def _slope(pop, v, w, G=0.0, GE=0.0, I=0.0):
    c = P.CELLS[pop]
    return M._slope(M._MODEL[c.model], v, w, G, GE, I, 1 / c.C, c.v_rest, c.v_t, c.a, c.b, c.k, c.v_b, c.g_L, c.delta_T, 1 / c.tau_w)


def test_cell_equations():
    dv, du = _slope("D1", -50.0, 3.0, G=2.0, GE=-148.0, I=7.0)
    assert dv == pytest.approx(((-50 + 78.2) * (-50 + 29.7) - 3 + 7 + 2 * (-74 + 50)) / 15.2)
    assert du == pytest.approx(0.01 * (-20 * (-50 + 78.2) - 3))
    assert _slope("FSN", -60.0, 1.0)[1] == pytest.approx(0.2 * (0.025 * (-5) ** 3 - 1))
    assert _slope("FSN", -50.0, 1.0)[1] == pytest.approx(-0.2)
    dv, dw = _slope("TI", -50.0, 4.0, I=12.0)
    assert dv == pytest.approx((-(-50 + 55.1) + 1.7 * math.exp((-50 + 54.7) / 1.7) - 4 + 12) / 40)
    assert dw == pytest.approx((2.5 * (-50 + 55.1) - 4) / 20)
    assert _slope("STN", -75.0, 0.0)[1] == pytest.approx(0.3 * 5.2 / 333)       # a acts below -70 mV only
    assert _slope("STN", -65.0, 0.0)[1] == 0


def test_a_ta_cell_is_silent_or_fires_at_its_injected_current():
    assert M.isolated_cell_rate("TA", start="rest") == 0
    assert M.isolated_cell_rate("TA", start="firing") == pytest.approx(8, rel=0.15)


def test_fsn_recovery_acts_on_the_chosen_side():
    """`above` is the default: the cubic term acts above v_b, so u brakes the cell after a spike. `below` is the other option."""
    c, above, below = P.CELLS["FSN"], NetworkParams(), NetworkParams(fsn_recovery="below")
    assert above.fsn_recovery == "above"
    slope = lambda v: M._slope(4, v, 1.0, 0.0, 0.0, 0.0, 1 / c.C, c.v_rest, c.v_t, c.a, c.b, c.k, c.v_b, 0.0, 1.0, 1.0)[1]     # noqa: E731
    assert slope(-50.0) == pytest.approx(0.2 * (0.025 * 5**3 - 1)) and slope(-60.0) == pytest.approx(-0.2)
    G = 0.787 * 0.5 * 12.0
    braked, free = (M.isolated_cell_rate("FSN", g_ex=G, params=p) for p in (above, below))
    assert 0 < braked < 0.6 * free
    hz = []
    for p in (above, below):
        net = Network(replace(p, scale=SMALL), seed=1)
        net.advance(200.0)
        hz.append(np.histogram(net.advance(300.0)[1], net.off)[0][2] / net.sizes[2] / 0.3)
    assert 0 < hz[0] < 0.6 * hz[1]
    with pytest.raises(ValueError):
        NetworkParams(fsn_recovery="both")


@pytest.mark.parametrize("pop,model,side", [("D1", 0, 0.0), ("FSN", 1, -1.0), ("FSN", 4, 1.0)])
def test_fast_striatal_step_equals_the_plain_one(pop, model, side):
    c, rng, n, L = P.CELLS[pop], np.random.default_rng(0), M._BLOCK, 50
    B = np.zeros(10 * n)
    rows = (rng.uniform(-90, 39, L), rng.uniform(-50, 200, L), np.full(L, 1 / c.C), rng.normal(c.v_t, 1, L),
            *rng.uniform(0, 5, (3, L)), *rng.uniform(-300, 0, (3, L)))
    for k, r in enumerate(rows):
        B[k * n:k * n + L] = r
    v, w = rows[0].copy(), rows[1].copy()
    M._move(model, v, w, np.array(rows[4:7]), np.array(rows[7:]), 3.0, 0.1, rows[2], c.v_rest, rows[3], c.v_peak,
            c.a, c.b, c.k, c.v_b, c.g_L, c.delta_T, 1 / c.tau_w)
    M._move_quad(side, L, B, 3.0, 0.1, c.v_rest, c.v_peak, c.a, c.b, c.k, c.v_b)
    assert B[:L] == pytest.approx(v, rel=1e-9) and B[n:n + L] == pytest.approx(w, rel=1e-9)


@pytest.mark.parametrize("side", ["above", "below"])
def test_fsn_rate_under_its_mean_input_matches_another_solver(side):
    """One mean FSN under its mean cortical input (787 Hz x 0.5 nS x 12 ms, taken as constant): SciPy's solver, with the
    equations typed again, gives the same rate."""
    from scipy.integrate import solve_ivp

    G = 0.787 * 0.5 * 12.0

    def f(t, s):
        v, u = s
        on = v > -55 if side == "above" else v < -55
        return [((v + 64.4) * (v + 50) - u - G * v) / 80, 0.2 * ((0.025 * (v + 55) ** 3 if on else 0) - u)]

    top = lambda t, s: s[0] - 25        # noqa: E731
    top.terminal = True
    s, t, times = [-64.4, 0.0], 0.0, []
    while len(times) < 12:
        r = solve_ivp(f, (t, t + 500), s, events=top, rtol=1e-9, atol=1e-9)
        t = r.t_events[0][0]
        s = [-60.0, r.y[1, -1]]
        times.append(t)
    want = 1000 / (times[-1] - times[-2])
    assert M.isolated_cell_rate("FSN", g_ex=G, params=NetworkParams(fsn_recovery=side)) == pytest.approx(want, rel=0.02)


def test_tsodyks_matches_a_fine_euler_solution():
    U, t_rec, t_fac, t_syn = 0.29, 902.0, 53.0, 11.0
    s, h = np.array([0.0, 1.0, 0.0]), 0.001
    u, x, y, z = 0.0, 1.0, 0.0, 0.0
    for gap in (0.0, 10.0, 25.0, 3.0):
        for _ in range(round(gap / h)):
            u, x, y, z = u - h * u / t_fac, x + h * z / t_rec, y - h * y / t_syn, z + h * (y / t_syn - z / t_rec)
        u += U * (1 - u)
        r = u * x
        x, y = x - r, y + r
        assert M._tsodyks(s, gap, U, t_rec, t_fac, t_syn) == pytest.approx(r, rel=2e-3)
    assert M._tsodyks(np.array([0.0, 1.0, 0.0]), 0.0, 0.196, 969.0, 0.0, 2.1) == pytest.approx(0.196)


def test_in_vitro_rates_do_not_depend_on_the_step():
    for p in ("TA", "TI", "SNr"):
        assert M.isolated_cell_rate(p) > 5
        assert M.isolated_cell_rate(p, dt=0.1) == pytest.approx(M.isolated_cell_rate(p, dt=0.02), rel=0.03)


# ---------------------------------------------------------------- wiring


def _sources(net, name):
    """For each target, its sorted list of sources."""
    ptr, tgt = net.out_targets(name)
    src = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    return src, tgt


def test_every_target_gets_its_fan_in(net):
    for q in net.rows:
        _, tgt = _sources(net, q.name)
        assert (np.bincount(tgt, minlength=net.params.sizes()[q.post]) == q.fan_in).all(), q.name
    assert net.n_synapses == sum(q.fan_in * net.params.sizes()[q.post] for q in net.rows)


def test_wiring_rules(net):
    src, tgt = _sources(net, "D2-D2")
    assert (src != tgt).all() and len(np.unique(src * 100000 + tgt)) == len(src)        # distinct sources
    src, _ = _sources(net, "TI-FSN")
    assert src.max() < max(1, round(0.1 * net.params.sizes()["TI"]))
    big = Network(NetworkParams(scale=0.1), seed=2)
    n = big.params.sizes()["D1"]
    src, tgt = _sources(big, "D2-D1")
    d = np.abs(src - tgt)
    assert np.minimum(d, n - d).max() <= 700 and n > 1500                               # 1400 of each type
    src, tgt = _sources(big, "FSN-D1")
    m = big.params.sizes()["FSN"]
    d = np.abs(src - tgt * m // n)
    assert np.minimum(d, m - d).max() <= 6                                              # 540 MSNs an FSN reaches


def test_action_channels():
    net = Network(NetworkParams(scale=SMALL, channels="D1+D2"), seed=1)
    for name in ("D1-SNr", "D2-TI", "TI-SNr"):
        src, tgt = _sources(net, name)
        assert (src % 2 == tgt % 2).all()
    a, b = net.pool("D1", 0, 0.2), net.pool("D1", 1, 0.2)
    assert not set(a) & set(b) and len(a) == pytest.approx(0.1 * net.params.sizes()["D1"], abs=1)
    assert set(a) < set(net.pool("D1", 0, 1.0))


# ---------------------------------------------------------------- the network


def test_reproducible_and_seeded():
    runs = [Network(NetworkParams(scale=SMALL), seed=s).advance(100.0) for s in (3, 3, 4)]
    assert np.array_equal(runs[0][0], runs[1][0]) and np.array_equal(runs[0][1], runs[1][1])
    assert not np.array_equal(runs[0][1], runs[2][1])


def test_a_spike_arrives_after_its_delay():
    """One TI spike raises the STN's GABA conductance by g after 1 ms, and by nothing before."""
    net = Network(NetworkParams(scale=SMALL, silent=P.POPS, ext_factor=dict.fromkeys(P.POPS, 0.0)), seed=1)
    row = [q.name for q in net.rows].index("TI-STN")
    net.advance(1.0)
    st, ti = net._state, P.POPS.index("TI")
    st.ring_n[net.step % len(st.ring_n), ti], st.ring_i[net.step % len(st.ring_n), net.off[ti]] = 1, 0
    at = slice(net._wiring.chan[row], net._wiring.chan[row] + net.params.sizes()["STN"])
    ptr, _ = net.out_targets("TI-STN")
    net.advance(1.0)
    assert not st.g[at].any()
    net.advance(0.1)
    assert st.g[at].sum() == pytest.approx(ptr[1] * 0.08 * math.exp(-0.1 / 8.0)) and ptr[1] > 0


def test_external_input_has_the_rate_and_modulation():
    """With silent cells the mean AMPA conductance is rate x g x tau; 1 Hz modulation moves it by 11%."""
    net = Network(NetworkParams(scale=SMALL, silent=P.POPS, state="slow"), seed=1)
    d1 = slice(0, net.params.sizes()["D1"])
    want = 0.448 * 0.5 * 12.0
    for f in (1.11, 0.89):
        net.advance(200.0)
        g = []
        for _ in range(30):
            net.advance(10.0)
            g.append(net._state.g[d1].mean())
        assert np.mean(g) == pytest.approx(f * want, rel=0.02)


def test_silenced_nuclei_and_bursts():
    net = Network(NetworkParams(scale=SMALL, silent=("STN",)), seed=1)
    _, i = net.advance(300.0)
    lo, hi = net.off[6], net.off[7]
    assert not ((i >= lo) & (i < hi)).any()
    pool = net.pool("D1", 0, 0.5)
    _, i = net.advance(100.0, bursts=[("D1", pool, 3.0)])
    rest = np.setdiff1d(np.arange(net.params.sizes()["D1"]), pool)
    assert np.isin(i, pool).sum() / len(pool) > 3 * np.isin(i, rest).sum() / len(rest)


def test_step_size_changes_little():
    """Rates of a small network at 0.1 and 0.05 ms agree within sampling noise."""
    f = []
    for dt in (0.1, 0.05):
        net = Network(NetworkParams(scale=SMALL, modulated=False), Numerics(dt_ms=dt), seed=5)
        net.advance(500.0)
        _, i = net.advance(1000.0)
        f.append(np.histogram(i, net.off)[0] / net.sizes)
    pick = [P.POPS.index(p) for p in ("FSN", "TI", "SNr", "STN")]
    assert f[0][pick] == pytest.approx(f[1][pick], rel=0.15)


# ---------------------------------------------------------------- plant


def test_plant_interface():
    plant = Lindahl2016Plant(PlantConfig(network=NetworkParams(dop=0.0, scale=SMALL)), seed=2)
    assert isinstance(plant, Plant)
    off = [plant.step(0.3, StimCommand()).observation.mean("stn_rate") for _ in range(2)][1]
    r = plant.step(0.2, StimCommand(on=True, amplitude=100.0))
    assert len(r.observation.values["ti_rate"]) == 200 and len(r.pulses) == 0
    assert r.observation.mean("stn_rate") > off
    assert plant.step(0.2, StimCommand(amplitude=-300.0)).observation.mean("stn_rate") < off
    t, i = plant.spikes()
    assert t.max() <= 1000.0 + 1e-6 and len(t) == len(i)
    for bad in (StimCommand(frequency_hz=130.0), StimCommand(amplitude=1e6)):
        with pytest.raises(StimCommandError):
            plant.step(0.1, bad)
    with pytest.raises(ValueError):
        plant.step(0.0005, StimCommand())


def test_plant_counts_every_spike():
    plant = Lindahl2016Plant(PlantConfig(network=NetworkParams(scale=SMALL)), seed=2)
    total = sum(plant.step(0.05, StimCommand()).observation.values["snr_rate"].sum() for _ in range(4))
    _, i = plant.spikes()
    lo, hi = plant.net.off[5], plant.net.off[6]
    assert total / 1000.0 * (hi - lo) == pytest.approx(((i >= lo) & (i < hi)).sum())


# ---------------------------------------------------------------- measures


def test_measures_on_known_trains():
    rng = np.random.default_rng(0)
    T, n = 40_000.0, 60
    drive = lambda t: 1 + 0.9 * np.sin(2 * np.pi * 20 * t / 1000)       # noqa: E731
    t = rng.uniform(0, T, 40 * 2 * int(T / 1000) * n)
    c = rng.integers(0, n, len(t))
    beat = rng.random(len(t)) * 2 < drive(t + np.where(c % 2, 25.0, 0.0))        # odd cells half a cycle off
    flat = rng.random(len(t)) < 0.5
    x, y = (an.trains(t[k], c[k], np.arange(n), 0, T) for k in (beat, flat))
    assert x.sum() == beat.sum()
    assert an.fano(an.population(t[flat], 0, T)) == pytest.approx(1, abs=0.05)
    assert an.fano(an.population(t[beat & (c % 2 == 0)], 0, T)) > 2
    assert an.oscillation_index(x) > 1.5 * an.oscillation_index(y)
    assert an.oscillation_index(y) == pytest.approx(8 / 128, rel=0.1)       # flat spectrum; 2 Hz bins from 16 to 24
    assert an.cv_isi(t[flat], c[flat], np.arange(n)) == pytest.approx(1, abs=0.05)
    even, odd = np.arange(0, n, 2), np.arange(1, n, 2)
    a, b = an.pairs(rng, even, odd, 100)
    level, sig = an.coherence(x[a], x[b], 20.0, 128)
    assert level > sig > an.coherence(y[a], y[b], 20.0, 128)[0]
    ph = an.phases(x, an.BAND)
    assert np.cos(an.phase_relation(ph[a], ph[b])[0]) < -0.9
    a, b = an.pairs(rng, even, even, 100)
    assert (a != b).all() and np.cos(an.phase_relation(ph[a], ph[b])[0]) > 0.9


@pytest.mark.slow
@pytest.mark.parametrize("scale", [0.04, 0.1])
def test_cost(scale):
    """What a simulated second costs (printed with -s), to size the long runs."""
    import time

    print()
    for dop in (0.8, 0.0):
        t0 = time.perf_counter()
        net = Network(NetworkParams(scale=scale, dop=dop), seed=9000)
        net.advance(1.0)
        t1 = time.perf_counter()
        _, i = net.advance(1000.0)
        t2 = time.perf_counter()
        hz = np.histogram(i, net.off)[0] / net.sizes
        print(f"scale {scale} dop {dop}: build {t1 - t0:.1f} s, {net.n_synapses / 1e6:.2f} M synapses, {t2 - t1:.2f} s per s;",
              " ".join(f"{p} {r:.1f}" for p, r in zip(P.POPS, hz)))
