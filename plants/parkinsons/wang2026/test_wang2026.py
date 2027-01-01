"""The Wang et al. (2026) parts on hand-made cases, and the constants against each other. Not a result:
there is no network. Reversal potentials and inputs used here are made up."""
import numpy as np
import pytest

from plants.parkinsons.wang2026 import measures as me
from plants.parkinsons.wang2026 import params as P
from plants.parkinsons.wang2026 import parts


def test_every_pathway_has_one_of_everything():
    paths = set(P.FAN_IN)
    assert len(paths) == 19 and {p for path in paths for p in path} == set(P.POPULATIONS)
    assert set(P.DELAY) == paths
    for state in P.STATES:
        assert set(parts.synaptic_conductances(state)) == paths
    kinds = [P.ALPHA_PATHS, frozenset(P.TAU_DEXP), P.WAVEFORM_NOT_FOUND]
    assert frozenset().union(*kinds) == paths and sum(map(len, kinds)) == 19


def test_states_change_in_the_direction_the_text_gives():
    h, pd = P.STATES["healthy"], P.STATES["parkinsonian"]
    assert pd["g_m"] < h["g_m"] and pd["gpe", "gpe"] > h["gpe", "gpe"]
    assert pd["rctx", "d1"] < h["rctx", "d1"] and pd["rctx", "d2"] < h["rctx", "d2"]


def test_band_powers_were_copied_right():
    for table in P.BAND_POWER.values():
        for healthy, pd, ratio in table.values():
            assert healthy / pd == pytest.approx(ratio, abs=6e-5)
    assert all(r > 1 for *_, r in P.BAND_POWER["delta"].values())
    assert all(r < 1 for *_, r in P.BAND_POWER["beta"].values())


def test_wiring():
    w = parts.random_wiring(np.random.default_rng(0), allow_self=False)
    for path, k in P.FAN_IN.items():
        assert (w[path].sum(axis=1) == k).all() and set(np.unique(w[path])) <= {0.0, 1.0}
    for p in ("d1", "d2", "gpe"):
        assert np.trace(w[p, p]) == 0
    assert any(np.trace(parts.random_wiring(np.random.default_rng(s), allow_self=True)["gpe", "gpe"]) > 0
               for s in range(5))
    with pytest.raises(TypeError):
        parts.random_wiring(np.random.default_rng(0))


def test_initial_voltage():
    v = np.concatenate([parts.initial_voltage("stn", np.random.default_rng(s)) for s in range(200)])
    assert -67 <= v.min() < -66.9 and -62.1 < v.max() <= -62
    with pytest.raises(KeyError):
        parts.initial_voltage("rctx", np.random.default_rng(0))


def test_alpha_waveform():
    t = np.arange(0, 60, 0.01)
    s = parts.alpha_waveform(t, 3.0)
    assert (s[t < 3.0] == 0).all()
    assert s.max() == pytest.approx(np.exp(-1), rel=1e-6) and t[s.argmax()] == pytest.approx(8.0, abs=0.011)


@pytest.mark.parametrize("path,part", [(p, c) for p, d in P.TAU_DEXP.items() for c in d])
def test_double_exponential_peaks_at_one(path, part):
    tau_d, tau_r = P.TAU_DEXP[path][part]
    t = np.arange(0, 60, 0.002)
    s = parts.double_exponential_waveform(t, P.DELAY[path], tau_d, tau_r)
    peak = P.DELAY[path] + tau_d * tau_r / (tau_d - tau_r) * np.log(tau_d / tau_r)
    assert (s[t <= P.DELAY[path]] == 0).all()
    assert s.max() == pytest.approx(1.0, abs=1e-5) and t[s.argmax()] == pytest.approx(peak, abs=0.003)


def test_synaptic_current_averages_over_the_sources():
    w = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    i = parts.synaptic_current([-60.0, -60.0], [1.0, 0.0, 0.5], w, g=0.2, e_rev=0.0)
    assert i == pytest.approx([0.2 * 0.5 * -60, 0.2 * 0.5 * -60])      # inward: excites
    with pytest.raises(TypeError):
        parts.synaptic_current([-60.0], [1.0], np.ones((1, 1)), g=0.2)


def test_spike_detection_needs_an_upward_crossing():
    assert parts.crosses_threshold([-11, -10, -9, 5], [-10, -9, -11, 6]).tolist() == [True, False, False, False]


def _spikes(population, i_syn, ms=500.0):
    a, b, _, _ = P.IZHIKEVICH[population]
    v, u, n = -70.0, -14.0, 0
    for _ in range(int(ms / P.DT)):
        v, u, s = parts.cortex_step(population, v, u, i_syn, P.DT)
        n += int(s)
    return n, float(v)


def test_cortical_cell_is_silent_without_input():
    # -70 mV, u = -14 solves Eq. 6 with b = 0.2 and no input
    for p in ("rctx", "ictx"):
        n, v = _spikes(p, 0.0)
        assert n == 0 and v == pytest.approx(-70.0, abs=1e-6)
        assert _spikes(p, -10.0)[0] > 0          # an inward current makes it fire
        assert _spikes(p, 10.0)[0] == 0
    v, u, spiked = parts.cortex_step("rctx", 29.9, 0.0, 0.0, P.DT)
    assert spiked and v == -65.0 and u == pytest.approx(P.DT * 0.02 * 0.2 * 29.9 + 8.0)


def test_dbs_grid():
    assert len(P.DBS_FREQUENCIES) == 27 and P.DBS_FREQUENCIES[-1] == 130


@pytest.mark.parametrize("f", [5.0, 70.0, 125.0, 130.0])
def test_dbs_pulses(f):
    t = np.arange(0, int(P.T_STOP / P.DT)) * P.DT
    on = parts.dbs_current(t, f) > 0
    starts = t[on & ~np.r_[False, on[:-1]]]
    period = 1000 / f
    assert len(starts) == pytest.approx(2 * f, abs=1)
    assert np.allclose(starts, period / 2 - 0.3 + period * np.arange(len(starts)), atol=P.DT + 1e-6)
    assert on.sum() / len(starts) == pytest.approx(0.3 / P.DT, abs=1.0)
    assert set(np.unique(parts.dbs_current(t, f))) == {0.0, 80.0}


def test_dbs_matches_equation_10():
    t = np.random.default_rng(1).uniform(0, 100, 20000)        # off the edges
    period = 1000 / 70
    eq10 = 80.0 * (np.sin(2 * np.pi * t / period) > 0) * (1 - (np.sin(2 * np.pi * (t + 0.3) / period) > 0))
    assert np.array_equal(parts.dbs_current(t, 70.0), eq10)


def test_dbs_off_and_too_wide():
    assert not parts.dbs_current([0.0, 3.0], 0).any()
    with pytest.raises(ValueError):
        parts.dbs_current([0.0], 130.0, width=4.0)


def test_synchronization_index():
    rng = np.random.default_rng(0)
    one = rng.normal(size=20000)
    assert me.synchronization_index(np.tile(one, (10, 1))) == pytest.approx(1.0)
    assert me.synchronization_index(rng.normal(size=(10, 20000))) == pytest.approx(10 ** -0.5, abs=0.01)
    assert np.isnan(me.synchronization_index(np.ones((3, 5))))


def test_firing_rate():
    assert me.mean_firing_rate([[199.0, 200.0, 1999.0], [500.0], [2000.0]], 200.0, 2000.0) == pytest.approx(3 / 3 / 1.8)


def test_psd_of_a_rhythm():
    f, p = me.spike_psd([np.arange(200.0, 2000.0, 50.0)] * 10, 200.0, 2000.0,
                        bin_ms=1.0, pooled=False, remove_mean=True)
    assert f[1] == pytest.approx(1 / 1.8)                       # 0.56 Hz (2.7.4)
    low = f < 30
    assert f[low][p[low].argmax()] == pytest.approx(20.0, abs=1.7)
    assert me.band_power(f, p, "beta") > 50 * me.band_power(f, p, "delta")


def test_spectrum_settings_are_required_and_matter():
    rng = np.random.default_rng(2)
    trains = [np.sort(rng.uniform(200, 2000, 50)) for _ in range(10)]
    kw = dict(bin_ms=1.0, pooled=False)
    raw, centred = (me.band_power(*me.spike_psd(trains, 200.0, 2000.0, remove_mean=m, **kw), "delta")
                    for m in (False, True))
    assert raw > 1.5 * centred                                  # the mean rate leaks into 1-4 Hz
    with pytest.raises(TypeError):
        me.spike_psd(trains, 200.0, 2000.0)


def test_psd_total_is_the_variance():
    rng = np.random.default_rng(3)
    trains = [np.sort(rng.uniform(0, 1800, 90)) for _ in range(40)]
    f, p = me.spike_psd(trains, 0.0, 1800.0, bin_ms=1.0, pooled=False, remove_mean=True)
    var = np.mean([np.histogram(s, np.arange(0, 1801))[0].var() for s in trains]) * 1e6
    assert p.sum() * f[1] == pytest.approx(var, rel=0.02)


def test_relative_deviation():
    d = me.relative_deviation([2.0, 1.0, 1.5], pd_power=1.0, healthy_to_pd=1.5)
    assert d == pytest.approx([1.0, 1.0, 0.0])
    assert np.isnan(me.relative_deviation([1.5, 1.5], pd_power=1.0, healthy_to_pd=1.5)).all()
