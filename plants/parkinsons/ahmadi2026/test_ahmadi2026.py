"""Ahmadi 2026: the equations against plain references, the measures on made-up activity, the shared interface. No result."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from adapters.interface import Plant, StimCommand, StimCommandError, StimLimits, StimState
from plants.parkinsons.ahmadi2026 import Network, Readings, Wiring
from plants.parkinsons.ahmadi2026 import analysis as a
from plants.parkinsons.ahmadi2026 import params as p
from plants.parkinsons.ahmadi2026.controlled import UNITS, AhmadiPlant

MS = p.STEPS_PER_MS


def alone(n=1, **kw):
    return Network(Wiring(0, n_e=n, n_i=1, p_connect=0.0), 0, **kw)


def quiet(monkeypatch):
    monkeypatch.setattr(p, "NOISE_SD", 0.0)


# ---------------------------------------------------------------- one cell


@pytest.mark.parametrize("spike_at", ["peak", "threshold"])
def test_one_cell_fires_when_a_reference_solver_says(monkeypatch, spike_at):
    quiet(monkeypatch)
    readings = Readings(spike_at=spike_at)

    def eq1(_, v):
        return (-30.0 * (v + 70.0) + 60.0 * np.exp((np.minimum(v, 0.0) + 50.0) / 2.0) + 700.0) / 250.0

    def hit(_, v):
        return v[0] - readings.cutoff

    hit.terminal = True
    first, later = (solve_ivp(eq1, (0, 200), [v0], events=hit, rtol=1e-10, atol=1e-10, method="LSODA").t[-1] for v0 in (-70.0, -68.0))
    spikes = alone(readings=readings).advance(200 * MS)
    times = (spikes[spikes[:, 1] == 0, 0] + 1) * p.DT_MS
    assert times[0] == pytest.approx(first, abs=0.02)
    np.testing.assert_allclose(np.diff(times), later + p.T_REF_MS, atol=0.025)


def test_the_voltage_is_clamped_while_refractory(monkeypatch):
    quiet(monkeypatch)
    net = alone()
    t = net.advance(60 * MS)[0, 0]
    net = alone()
    net.advance(t + 1)
    for _ in range(170):
        assert net.v[0] == p.V_RESET
        net.advance(1)
    assert net.v[0] == p.V_RESET
    net.advance(1)
    assert net.v[0] > p.V_RESET


def test_noise_has_the_stated_size_and_is_not_shared():
    net, seen = alone(499), []
    for _ in range(100):
        net.advance(10)
        seen.append(net._held.copy())
    seen = np.array(seen)
    assert seen.std() == pytest.approx(7.0, rel=0.02) and abs(seen.mean()) < 0.15
    assert abs(np.corrcoef(seen[:, 0], seen[:, 1])[0, 1]) < 0.4 and abs(np.corrcoef(seen[:-1].ravel(), seen[1:].ravel())[0, 1]) < 0.02


# ---------------------------------------------------------------- synapses and wiring


@pytest.mark.parametrize("source,weight,tau", [(0, 0.1, 2.0), (2, 0.49, 6.5)])
def test_a_spike_gives_the_printed_conductance(monkeypatch, source, weight, tau):
    quiet(monkeypatch)
    wiring = Wiring(0, n_e=2, n_i=2, p_connect=1.0)
    net = Network(wiring, 0)
    net.v[source] = -30.0  # fires within the first steps
    t0 = None
    trace = []
    for t in range(30 * MS):
        s = net.advance(1, np.array([-p.I_DC]))  # no drive, so the others stay silent
        if len(s):
            assert t0 is None and s[0, 1] == source
            t0 = t
        trace.append((net.ge if source < 2 else net.gi).copy())
    trace = np.array(trace)
    lag = (np.arange(len(trace)) - t0) * p.DT_MS - p.DELAY_MS
    want = np.where(lag >= 0, weight * lag / tau * np.exp(1 - lag / tau), 0.0)
    for target in set(range(4)) - {source}:
        np.testing.assert_allclose(trace[:, target], want, atol=1e-9)
    assert (trace[:, source] == 0).all()  # no self-connection
    assert trace.max() == pytest.approx(weight, rel=1e-4) and lag[np.argmax(trace[:, 1])] == pytest.approx(tau, abs=0.011)


def plain(wiring, v, stim, held, w_exc, w_inh):
    """Eqs. 1 to 3 in plain Python, from each spike's own alpha function."""
    n, h = wiring.n, p.DT_MS
    sent, hold, spikes, v = [], np.zeros(n, int), [], v.copy()
    linked = np.zeros((n, n), bool)
    for j in range(n):
        linked[j, wiring.target[wiring.start[j]: wiring.start[j + 1]]] = True

    def g(time, kind):
        out = np.zeros(n)
        for at, j in sent:
            s = time - at - 2.0
            if (j < wiring.n_e) == (kind == 0) and s > -1e-9:
                tau, w = ((2.0, w_exc), (6.5, w_inh))[kind]
                out += linked[j] * w * s / tau * math.exp(1 - s / tau)
        return out

    for t in range(len(stim)):
        def f(x, time):
            exc, inh = g(time, 0), g(time, 1)
            return (-30.0 * (x + 70.0) + 60.0 * np.exp((np.minimum(x, 0.0) + 50.0) / 2.0) - exc * x - inh * (x + 80.0)
                    + 700.0 + held[t // 10] + stim[t]) / 250.0
        t0 = t * h
        k1 = f(v, t0)
        k2 = f(v + h / 2 * k1, t0 + h / 2)
        k3 = f(v + h / 2 * k2, t0 + h / 2)
        k4 = f(v + h * k3, t0 + h)
        free = hold == 0
        hold[~free] -= 1
        v = np.where(free, v + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), v)
        for i in np.flatnonzero(free & (v >= 0.0)):
            v[i], hold[i] = p.V_RESET, 170
            sent.append((t0 + h, i))
            spikes.append((t, i))
    return np.array(spikes), v


def test_network_matches_a_plain_loop(monkeypatch):
    # larger weights, so that a handful of cells feel each other
    for name, weight in (("W_EE", 4.0), ("W_EI", 4.0), ("W_IE", 5.0), ("W_II", 5.0)):
        monkeypatch.setattr(p, name, weight)
    wiring = Wiring(3, n_e=6, n_i=3, p_connect=0.5)
    net = Network(wiring, 5, readings=Readings(start="uniform"))
    n = 45 * MS
    stim = np.zeros(n)
    stim[1500:1700] = 250.0
    held = p.NOISE_SD * np.random.default_rng([5, 1]).standard_normal((n // 10, 9))
    twin = net.copy()
    want, v = plain(wiring, net.v, stim, held, 4.0, 5.0)
    got = net.advance(n, stim)
    assert len(want) > 10 and len(set(want[:, 1])) == 9
    np.testing.assert_array_equal(got, want)
    np.testing.assert_allclose(net.v, v, atol=1e-6)
    # the same run in uneven pieces, from a copy
    parts, at = [], 0
    for size in (7, 1, 1492, 333, n - 1833):
        s = twin.advance(size, stim[at: at + size])
        s[:, 0] += at
        parts.append(s)
        at += size
    np.testing.assert_array_equal(np.concatenate(parts), want)
    np.testing.assert_array_equal(twin.v, net.v)


def test_wiring_is_random_with_the_printed_probability():
    w = Wiring(1)
    degree = np.diff(w.start)
    assert (w.n_e, w.n_i) == (800, 200) and degree.mean() == pytest.approx(99.9, rel=0.02)
    assert degree.std() == pytest.approx(math.sqrt(999 * 0.09), rel=0.15)  # drawn pair by pair, so the number varies
    source = np.repeat(np.arange(w.n), degree)
    assert not (source == w.target).any()
    assert not np.array_equal(Wiring(2).target[:100], w.target[:100])


def test_seeds_and_settings():
    w = Wiring(0, n_e=40, n_i=10)
    x, y, z = (Network(w, s, readings=Readings(start="uniform")).advance(100 * MS) for s in (0, 0, 1))
    np.testing.assert_array_equal(x, y)
    assert x.shape != z.shape or not np.array_equal(x, z)
    for make in (lambda: Readings(spike_at="top"), lambda: Readings(noise_step_ms=0.013), lambda: Readings(noise_step_ms=0.0),
                 lambda: Readings(start="zero"), lambda: Network(w, 0, tau_in=0.0), lambda: Network(w, 0).advance(5, np.zeros(4))):
        with pytest.raises(ValueError):
            make()


# ---------------------------------------------------------------- measures


def test_fano_factor_and_its_unit():
    x = np.random.default_rng(0).poisson(27.0, 200_000).astype(float)
    assert a.pff(x) == pytest.approx(1.0, abs=0.02)  # Sec. 2.5.2: near one for a Poisson-like network, in counts
    assert a.pff(x / 10) == pytest.approx(a.pff(x) / 10)
    assert math.isnan(a.pff(np.zeros(5)))


def test_counts_and_intervals():
    spikes = np.array([(0, 0), (99, 1), (100, 0), (299, 2), (300, 0), (700, 0)])
    assert a.counts(spikes, 8, (0, 3)).tolist() == [2, 1, 1, 1, 0, 0, 0, 1]
    assert a.counts(spikes, 8, (1, 3)).tolist() == [1, 0, 1, 0, 0, 0, 0, 0]
    cv = a.isi_cv(spikes, 4)
    assert cv[0] == pytest.approx(np.std([100, 200, 400]) / np.mean([100, 200, 400])) and np.isnan(cv[1:]).all()


def wave(hz=27.3, n=1500, shift=0.0):
    t = np.arange(n) + 0.5
    return 27.0 + 15.0 * np.cos(2 * np.pi * hz * (t - shift) / 1000.0)


def test_peak_frequency_and_peak_times():
    assert a.peak_hz(wave(), 512) == pytest.approx(27.34375) and a.peak_hz(wave(), 256) == pytest.approx(27.34375)
    assert math.isnan(a.peak_hz(np.zeros(1500), 512))
    peaks = a.Peaks(2.0, 0.5)
    t, height = peaks.find(wave(shift=10.0), 1000 / 27.3)
    np.testing.assert_allclose(t, 10.0 + np.arange(len(t)) * 1000 / 27.3, atol=0.6)
    assert height.max() < 42.0 and height.min() > 40.0
    bumpy = wave(hz=25.0) + 6.0 * np.exp(-0.5 * ((np.arange(1500) % 40 - 20) / 2.0) ** 2)  # a small bump in every trough
    np.testing.assert_allclose(np.diff(peaks.find(bumpy, 36.6)[0]), 40.0)
    at, _ = peaks.next(wave(shift=10.0), 36.6, t[2], t[2] + 1.0)  # the peak just before the pulse is not taken again
    assert at == t[3]
    assert math.isnan(peaks.next(wave(), 36.6, 1490.0, 1495.0)[0])


def test_response_curves_have_the_papers_signs():
    assert a.nprc(100.0, 136.0, 36.0) == 0.0 and a.nprc(100.0, 127.0, 36.0) == pytest.approx(0.25)  # early: positive
    assert a.nprc(100.0, 145.0, 36.0) == pytest.approx(-0.25) and a.narc(40.0, 30.0) == pytest.approx(-0.25)


# ---------------------------------------------------------------- the shared interface


LIMITS = StimLimits(frequency_hz=(1.0, 200.0), amplitude=(0.0, 250.0), amplitude_units=UNITS, pulse_width_ms=(0.1, 5.0), on_off=True)


def plant(seed=0):
    return AhmadiPlant(Wiring(0, n_e=40, n_i=10), LIMITS, StimState(130.0, 200.0, 2.0, on=False), seed, warmup_ms=50,
                       readings=Readings(start="uniform"))


def test_plant_steps_and_repeats():
    x, on = plant(), StimCommand(on=True)
    assert isinstance(x, Plant)
    one = x.step(0.1, on)
    assert {k: len(v) for k, v in one.observation.values.items()} == dict.fromkeys(
        ("activity", "excitatory_activity", "inhibitory_activity"), 100)
    assert len(one.pulses) == 13 and one.observation.values["activity"].sum() > 0
    mix = 0.8 * one.observation.values["excitatory_activity"] + 0.2 * one.observation.values["inhibitory_activity"]
    np.testing.assert_allclose(one.observation.values["activity"], mix)
    x.reset()
    parts = [x.step(0.001, on) for _ in range(100)]  # the 2 ms pulses outlast these steps
    assert sum(len(r.pulses) for r in parts) == 13
    np.testing.assert_array_equal(np.concatenate([r.observation.values["activity"] for r in parts]), one.observation.values["activity"])
    x.reset()
    assert not np.array_equal(x.step(0.1, StimCommand(on=False)).observation.values["activity"], one.observation.values["activity"])


def test_plant_refuses_what_it_cannot_do():
    x = plant()
    for bad in (StimCommand(amplitude=251.0), StimCommand(pulse_width_ms=0.333), StimCommand(frequency_hz=500.0)):
        with pytest.raises(StimCommandError):
            x.step(0.01, bad)
    with pytest.raises(ValueError):
        x.step(0.0005, StimCommand())
    with pytest.raises(ValueError):
        AhmadiPlant(x.wiring, StimLimits(amplitude=(0.0, 1.0), amplitude_units="mA"), StimState(130.0, 0.0, 2.0, on=False))
