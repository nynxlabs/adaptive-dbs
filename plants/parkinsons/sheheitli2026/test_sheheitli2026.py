"""Checks that the pieces do what the text says, on small networks and made-up signals. Nothing here is a result."""
import math

import numpy as np
import pytest

from adapters import Plant, StimCommand, StimCommandError, StimLimits, StimState
from plants.parkinsons.sheheitli2026 import Network, Readings, Wiring, isolated_cells
from plants.parkinsons.sheheitli2026 import analysis as a
from plants.parkinsons.sheheitli2026 import params as p
from plants.parkinsons.sheheitli2026.controlled import UNITS, SheheitliPlant


def reference(wiring, c_bar, coupling, seed, n, stim, delay_ms):
    """The same equations written the slow way: one gating variable per cell and a dense matrix."""
    net = Network(wiring, c_bar, coupling, seed, delay_ms=delay_ms)
    size, ns = len(net.v), wiring.n_stn
    link = np.zeros((size, size))
    for j in range(size):
        link[j, wiring.target[wiring.start[j]: wiring.start[j + 1]]] = 1.0
    v, u = net.v.copy(), net.u.copy()
    pops = {"S": slice(0, ns), "G": slice(ns, size)}
    if wiring.loop:
        paths = [("S", "G", coupling / (0.2 * ns), 2.0, 0.0, delay_ms), ("G", "S", coupling / (0.2 * wiring.n_gpe), 6.0, -80.0, delay_ms),
                 ("G", "G", 0.10 / (0.2 * wiring.n_gpe), 6.0, -80.0, 1.0)]
    else:
        paths = [("S", "S", coupling / (0.2 * ns), 1.5, 0.0, 0.0)]
    s = [np.zeros(size) for _ in paths]
    fired, lfp, spikes = [], [], []
    for t in range(n):
        push = net._drive + np.where(np.arange(size) < ns, stim[t], 0.0)

        def currents(v):
            total = np.zeros(size)
            for (src, dst, w, _, rev, _), gate in zip(paths, s):
                total[pops[dst]] += (w * gate[pops[src]] @ link[pops[src], pops[dst]]) * (rev - v[pops[dst]])
            return total

        for _ in range(2):
            v = v + 0.025 * (0.04 * v * v + 5 * v + 140 - u + push + currents(v))
        u = u + 0.05 * net._a * (net._b * v - u)
        hit = v >= 30
        v, u = np.where(hit, net._c, v), u + np.where(hit, net._d, 0.0)
        fired.append(hit)
        for k, (_, _, _, tau, _, delay) in enumerate(paths):
            back = t - round(delay / 0.05)
            s[k] = s[k] * (1 - 0.05 / tau) + (fired[back] if back >= 0 else 0.0)
        spikes += [(t, i) for i in np.flatnonzero(hit)]
        full = 0.04 * v * v + 5 * v + 140 - u + push + currents(v) if wiring.loop else currents(v)
        lfp.append(full[:ns].mean())
    return np.array(spikes), np.array(lfp)


@pytest.mark.parametrize("loop", [False, True])
def test_network_matches_the_equations_written_the_slow_way(loop):
    wiring = Wiring(3, loop=loop, n_stn=40, n_gpe=20)
    n, stim = 3000, np.where(np.arange(3000) % 400 < 4, 20.0, 0.0)
    want_spikes, want_lfp = reference(wiring, -54.0, 0.2, 5, n, stim, 3.0)
    net = Network(wiring, -54.0, 0.2, 5, delay_ms=3.0)
    first, x = net.advance(1100, stim[:1100])
    second, y = net.advance(n - 1100, stim[1100:])
    second[:, 0] += 1100
    assert len(want_spikes) > 100
    np.testing.assert_array_equal(np.concatenate([first, second]), want_spikes)
    np.testing.assert_allclose(np.concatenate([x, y]), want_lfp, rtol=1e-8, atol=1e-8)


def test_spreads_have_the_printed_bounds_and_medians():
    wiring = Wiring(0)
    net = Network(wiring, -58.0, 0.1, 0)
    c, eta = net._c, net._drive - p.STN.i_ext
    assert np.abs(c + 58.0).max() <= 6.32 and eta.min() >= -7.64 and eta.max() <= 17.64  # 6.31, -7.63, 17.63
    assert np.median(c) == pytest.approx(-58.0, abs=0.1) and np.median(eta) == pytest.approx(5.0, abs=0.2)
    assert abs(np.corrcoef(wiring.q_c, wiring.q_eta)[0, 1]) < 0.05
    assert Network(wiring, -50.0, 0.1, 0)._c.max() == -48.0
    np.testing.assert_allclose(net.u, 0.2 * net.v)
    assert net.v.min() >= -65.0 and net.v.max() <= -50.0


def test_wiring():
    wiring = Wiring(1)
    degree = np.diff(wiring.start)
    assert degree.mean() == pytest.approx(0.2 * p.N_STN, rel=0.01)
    source = np.repeat(np.arange(p.N_STN), degree)
    assert not (source == wiring.target).any()
    loop = Wiring(1, loop=True)
    assert (loop.middle[: p.N_STN] == loop.start[: p.N_STN]).all()  # no STN to STN
    assert (loop.middle - loop.start[:-1])[p.N_STN:].mean() == pytest.approx(0.2 * p.N_STN, rel=0.01)
    assert (loop.start[1:] - loop.middle).mean() == pytest.approx(0.2 * p.N_GPE, rel=0.02)


def test_seeds_and_coupling_change():
    wiring = Wiring(2, n_stn=100)
    runs = [Network(wiring, -56.0, 0.1, s).advance(2000)[1] for s in (0, 0, 1)]
    np.testing.assert_array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0], runs[2])
    net = Network(wiring, -56.0, 0.1, 0)
    net.advance(2000)
    before = net._ge.copy()
    assert before.any()
    net.set_coupling(0.15)
    np.testing.assert_allclose(net._ge, 1.5 * before)
    np.testing.assert_allclose(net._weight[0, 0], 0.15 / 20)


@pytest.mark.parametrize("loop", [False, True])
def test_starting_voltages_share_no_draws_with_the_wiring(loop):
    wiring = Wiring(3, loop=loop, n_stn=1000, n_gpe=1000)
    spreads = (wiring.q_c, wiring.q_eta) + ((wiring.q_xi,) if loop else ())
    for seed in (3, [3, 0], [3, 1], [3, 2]):
        v = Network(wiring, -56.0, 0.1, seed).v
        for start in (v[:1000], v[1000:]) if loop else (v,):
            assert all(abs(np.corrcoef(start, q)[0, 1]) < 0.15 for q in spreads)


def test_isolated_cells_ignore_each_other():
    many, one = isolated_cells(np.array([-65.0, -52.0]), 13.0), isolated_cells(np.array([-52.0]), 13.0)
    np.testing.assert_array_equal(many._c[:2], [-65.0, -52.0])
    many.v[1], many.u[1] = one.v[0], one.u[0]
    x, y = many.advance(20000)[0], one.advance(20000)[0]
    np.testing.assert_array_equal(x[x[:, 1] == 1, 0], y[y[:, 1] == 0, 0])


def test_bad_settings_are_refused():
    wiring = Wiring(0, n_stn=10)
    for make in (lambda: Readings(decay="rk4"), lambda: Network(wiring, -56.0, -0.1, 0), lambda: a.Measures(floor_kernel="box"),
                 lambda: Network(Wiring(0, loop=True, n_stn=10, n_gpe=5), -56.0, 0.1, 0, delay_ms=3.01),
                 lambda: Network(wiring, -56.0, 0.0, 0).set_coupling(0.1),
                 lambda: Network(wiring, -56.0, 0.1, 0).advance(10, np.zeros(9))):
        with pytest.raises(ValueError):
            make()


# ---------------------------------------------------------------- measures, on made-up signals


def nested(depth: float, seconds: int = 20) -> np.ndarray:
    """An 18 Hz wave carrying 300 Hz whose size follows its phase by `depth`, plus broad noise."""
    t = np.arange(int(seconds * a.FS_HZ)) / a.FS_HZ
    rng = np.random.default_rng(0)
    phase = 2 * np.pi * np.cumsum(18.0 + rng.normal(0, 8, len(t))) / a.FS_HZ
    narrow = a._analytic(rng.standard_normal(len(t)), 260.0, 340.0, 2).real
    return np.cos(phase) + (1 + depth * np.cos(phase)) * narrow + 0.02 * rng.standard_normal(len(t))


def test_spectral_peaks_and_coupling():
    x = nested(0.9)
    f, power = a.spectrum(x)
    assert f[1] == pytest.approx(0.37, abs=0.005)
    assert a.slow_peak(f, power) == pytest.approx(18.0, abs=1.0)
    hfo = a.hfo_peak(f, power, several="top")
    assert hfo == pytest.approx(300.0, abs=25.0)
    assert 0 < a.relative_beta(f, power) < 1
    linked, free = (a.coupling(y, 18.0, hfo, np.random.default_rng(1)) for y in (x, nested(0.0)))
    assert linked.p == pytest.approx(1 / 201) and linked.index > 10 * free.index
    assert math.isnan(a.coupling(x, 18.0, float("nan"), np.random.default_rng(1)).index)
    assert a.coupling(x, float("nan"), hfo, np.random.default_rng(1)).phase_hz == pytest.approx(18.0, abs=4.0)


def test_modulation_index_ends():
    bins = np.tile(np.arange(18), 10)
    assert a.modulation_index(bins, np.ones(180)) == pytest.approx(0.0, abs=1e-12)
    assert a.modulation_index(bins, (bins == 3).astype(float)) == pytest.approx(1.0)


def test_downsampling_keeps_the_band_and_drops_what_is_above():
    t = np.arange(2 * p.STEPS_PER_S) / p.STEPS_PER_S
    low, high = (a.downsample(np.sin(2 * np.pi * hz * t))[200:-200] for hz in (300.0, 900.0))
    assert np.std(low) == pytest.approx(math.sqrt(0.5), rel=0.02) and np.std(high) < 0.01


def test_spike_measures():
    burst = [k * 1000 + j * 80 for k in range(20) for j in range(4)]  # 4 spikes 4 ms apart, every 50 ms
    tonic = list(range(0, 20000, 600))  # every 30 ms: no interval is above 30
    spikes = np.array(sorted([(t, 0) for t in burst] + [(t, 1) for t in tonic]))
    isi, cell = a.intervals(spikes)
    assert a.bursting(isi, cell, 3).tolist() == [True, False, False]
    assert a.intraburst_hz(isi) == pytest.approx(1000 / 4.125) and a.interburst_hz(isi) == pytest.approx(26.0)  # 38 ms
    assert a.mean_rate(spikes, 20000, 3) == pytest.approx(len(spikes) / 3)
    even = np.stack([np.arange(0, 20000, 4), np.zeros(5000)], axis=1).astype(int)
    assert a.synchrony(even, 20000) == 0.0
    assert a.synchrony(np.repeat([[5, 0]], 7, axis=0), 400) == pytest.approx(3.0)  # one full bin of ten


def test_envelope_around_spikes_finds_the_lag():
    amplitude = np.ones(2800)
    amplitude[14::70] = 3.0  # a peak every 50 ms, 10 ms after each spike
    spikes = np.array([(k * 1000, 0) for k in range(40)] + [(300, 1)])
    out = a.triggered_envelope(spikes, amplitude, 2)
    assert len(out) == 141 and np.argmax(out[36:106]) + 36 == 70 + 14


# ---------------------------------------------------------------- the shared interface


LIMITS = StimLimits(frequency_hz=(1.0, 200.0), amplitude=(0.0, 100.0), amplitude_units=UNITS, pulse_width_ms=(0.05, 1.0), on_off=True)


def plant(loop=False, seed=0):
    return SheheitliPlant(Wiring(0, loop=loop, n_stn=60, n_gpe=30), -54.0, 0.1, LIMITS, StimState(130.0, 50.0, 0.3, on=False),
                          seed, warmup_s=0.2)


@pytest.mark.parametrize("loop", [False, True])
def test_plant_steps_and_repeats(loop):
    x = plant(loop)
    assert isinstance(x, Plant)
    on = StimCommand(on=True)
    one = x.step(0.1, on)
    assert len(one.observation.values["lfp"]) == 400 and len(one.observation.values["stn_rate"]) == 100
    assert len(one.pulses) == 13
    x.reset()
    parts = [x.step(0.004, on) for _ in range(25)]
    assert sum(len(r.pulses) for r in parts) == 13
    for name in ("lfp", "stn_rate"):
        np.testing.assert_array_equal(np.concatenate([r.observation.values[name] for r in parts]), one.observation.values[name])
    x.reset()
    assert not np.array_equal(x.step(0.1, StimCommand(on=False)).observation.values["lfp"], one.observation.values["lfp"])


def test_a_pulse_can_outlast_a_step():
    x, whole = plant(), plant()
    seen = []
    real = x.network.advance
    x.network.advance = lambda n, current: (seen.append(current.copy()), real(n, current))[1]
    for _ in range(12):
        x.step(0.001, StimCommand(frequency_hz=130.0, pulse_width_ms=1.0, amplitude=7.0, on=True))
    got = np.concatenate(seen)
    onsets = np.flatnonzero(np.diff(got, prepend=0.0) > 0)
    assert onsets.tolist() == [0, 154] and (got == 7.0).sum() == 40  # 7.69 ms is 153.8 steps
    whole.step(0.012, StimCommand(frequency_hz=130.0, pulse_width_ms=1.0, amplitude=7.0, on=True))
    np.testing.assert_array_equal(whole.network.v, x.network.v)


def test_plant_refuses_what_it_cannot_do():
    x = plant()
    for bad in (StimCommand(amplitude=101.0), StimCommand(pulse_width_ms=0.33), StimCommand(frequency_hz=500.0)):
        with pytest.raises(StimCommandError):
            x.step(0.01, bad)
    with pytest.raises(ValueError):
        x.step(0.0005, StimCommand())
    with pytest.raises(ValueError):
        SheheitliPlant(x.wiring, -54.0, 0.1, StimLimits(amplitude=(0.0, 1.0), amplitude_units="mA"), StimState(130.0, 0.0, 0.3, on=False))
