"""Tests of the parts. Every value passed for a setting we didn't find is made up to exercise the code:
round numbers, not estimates."""
from dataclasses import replace

import numpy as np
import pytest

from plants.parkinsons.koelman2019 import params, parts

AMPA = params.SYNAPSES["ctx", "stn", "ampa"]
GABAB = params.SYNAPSES["gpe", "stn", "gabab"]


def test_wiring():
    a = parts.random_afferents(np.random.default_rng(0), "control")
    assert {k: v.shape for k, v in a.items()} == {
        ("ctx", "stn"): (50, 20), ("gpe", "stn"): (50, 8), ("stn", "gpe"): (100, 10),
        ("gpe", "gpe"): (100, 6), ("imsn", "gpe"): (100, 30)}
    for (pre, _), rows in a.items():
        assert rows.min() >= 0 and rows.max() < params.CELLS[pre] + params.SURROGATES.get(pre, 0)
        assert all(len(set(r)) == len(r) for r in rows)
    assert a["gpe", "stn"].max() >= 100 and a["stn", "gpe"].max() >= 50     # stand-ins are used
    assert not (a["gpe", "gpe"] == np.arange(100)[:, None]).any()
    pd = parts.random_afferents(np.random.default_rng(0), "parkinsonian")
    assert pd["ctx", "stn"].shape == (50, 14)                               # 70% of 20
    with pytest.raises(ValueError):
        parts.random_afferents(np.random.default_rng(0), "healthy")


def test_no_self_inhibition_even_when_the_pool_is_exhausted(monkeypatch):
    # 109 of 110 sources: every row must be everyone but the cell itself
    monkeypatch.setitem(parts.AFFERENTS, ("gpe", "gpe"), 109)
    rows = parts.random_afferents(np.random.default_rng(1), "control")["gpe", "gpe"]
    for i, r in enumerate(rows):
        assert set(r) == set(range(110)) - {i}


def test_parkinsonian_changes():
    def pair(*key, table):
        return [parts.synapse(*key, s, table_state=table) for s in params.STATES]

    c, p = pair("gpe", "stn", "gabab", table="control")
    assert c == GABAB and p.g == pytest.approx(1.5 * c.g) and p.tau_decay == c.tau_decay + 2
    c, p = pair("gpe", "stn", "gabab", table="parkinsonian")
    assert p == GABAB and c.g == pytest.approx(p.g / 1.5) and c.tau_decay == p.tau_decay - 2
    c, p = pair("gpe", "stn", "gabaa", table="control")
    assert p.tau_decay == c.tau_decay                                       # only GABA_B lasts longer
    c, p = pair("imsn", "gpe", "gabaa", table="control")
    assert (p.g, p.u1) == (pytest.approx(4.5e-4), pytest.approx(0.45))
    c, p = pair("gpe", "gpe", "gabab", table="control")
    assert p.g == pytest.approx(0.6e-4) and p.u1 is None and p.tau_decay == c.tau_decay


def test_cortical_scaling_is_asked_for():
    with pytest.raises(ValueError, match="ctx_factor"):
        parts.synapse("ctx", "stn", "ampa", "parkinsonian", table_state="control")
    s = parts.synapse("ctx", "stn", "ampa", "parkinsonian", table_state="control", ctx_factor=2.0)
    assert s.g == pytest.approx(2 * AMPA.g)
    assert parts.synapse("ctx", "stn", "ampa", "control", table_state="control") == AMPA


@pytest.mark.parametrize("key", [k for k, s in params.SYNAPSES.items() if s.u1 is not None])
def test_first_spike_peaks_at_the_release_probability(key):
    # f_peak makes a unit event peak at 1 (after Eq. 13), so a rested synapse peaks at U1, t_peak later
    s = params.SYNAPSES[key]
    t = np.arange(0, 100, 0.01)
    x, _ = parts.synapse_response([10.0], t, s)
    assert np.all(x[t < 10] == 0)
    assert x.max() == pytest.approx(s.u1, rel=1e-4)
    assert t[x.argmax()] - 10 == pytest.approx(parts.peak_factor(s.tau_rise, s.tau_decay)[1], abs=0.02)


def euler(arrivals, t_end, syn, dt=0.001):
    """Eqs. 8-13 and 15 stepped directly, as a check on the exact solution."""
    f, _ = parts.peak_factor(syn.tau_rise, syn.tau_decay)
    a = b = g = u = 0.0
    r, hits, out = 1.0, {round(x / dt) for x in arrivals}, []
    for k in range(round(t_end / dt) + 1):
        if k in hits:
            u += syn.u1 * (1 - u)
            a, b, r = a + f * u * r, b + f * u * r, r - u * r
        out.append((b - a, g))
        a, b, g, r, u = (a - dt * a / syn.tau_rise, b - dt * b / syn.tau_decay,
                         g + dt * (params.K3 * (b - a) - params.K4 * g),
                         r + dt * (1 - r) / syn.tau_rec, u - dt * u / syn.tau_facil)
    return np.array(out).T


@pytest.mark.parametrize("key", [("gpe", "stn", "gabab"), ("stn", "gpe", "ampa"), ("imsn", "gpe", "gabaa")])
def test_exact_solution_matches_the_equations(key):
    s = params.SYNAPSES[key]
    arrivals = [5.0, 12.0, 14.0, 40.0]
    x, g = euler(arrivals, 80.0, s)
    # sampled between arrivals; the exact solution and the step agree to the step's own error
    t = np.arange(0.5, 80, 1.0)
    i = np.rint(t / 0.001).astype(int)
    ex, eg = parts.synapse_response(arrivals[::-1], t, s)                   # any order of arrivals
    np.testing.assert_allclose(ex, x[i], atol=2e-3 * x.max())
    if s.gabab:
        np.testing.assert_allclose(eg, g[i], atol=2e-3 * g.max())
        assert g.max() > 0
    else:
        assert np.all(eg == 0)


def test_short_term_plasticity_has_the_stated_direction():
    # "depression" from cortex and GPe, "facilitation" from the striatum (STN and GPe Cell Model)
    def second_over_first(key, gap=100.0):
        s = params.SYNAPSES[key]
        x, _ = parts.synapse_response([0.0, gap], np.arange(0, 2 * gap, 0.05), s)
        half = len(x) // 2
        return x[half:].max() / x[:half].max()

    assert second_over_first(("ctx", "stn", "ampa")) < 1
    assert second_over_first(("gpe", "stn", "gabaa")) < 1
    assert second_over_first(("gpe", "gpe", "gabaa")) < 1
    assert second_over_first(("imsn", "gpe", "gabaa")) > 1


def test_missing_plasticity_is_refused():
    s = params.SYNAPSES["gpe", "gpe", "gabab"]
    with pytest.raises(ValueError, match="plasticity"):
        parts.synapse_response([0.0], [1.0], s)
    parts.synapse_response([0.0], [1.0], replace(s, tau_rec=400, tau_facil=1, u1=0.2))


def test_currents():
    assert parts.synaptic_current(-60.0, 0.5, 0.0, AMPA) == pytest.approx(-60 * 0.5 * 4.44e-3)   # inward
    assert parts.synaptic_current(-60.0, 0.5, 0.0, params.SYNAPSES["gpe", "stn", "gabaa"]) > 0
    # Eq. 16: half open at G = Kd, whatever B - A is
    assert parts.synaptic_current(-60.0, 0.9, params.KD, GABAB) == pytest.approx(3.75e-3 / 2 * 35)
    assert parts.synaptic_current(-60.0, 0.9, 0.0, GABAB) == 0
    nmda = params.SYNAPSES["ctx", "stn", "nmda_distal"]
    assert parts.mg_block(0.0) == pytest.approx(3.57 / 4.57)
    assert parts.synaptic_current(-60.0, 0.5, 0.0, nmda) == pytest.approx(
        5.04e-3 * 0.5 * -60 / (1 + np.exp(3.72) / 3.57))


def test_poisson_trains():
    s = parts.poisson_trains(np.random.default_rng(0), 1000, params.RATE_CTX, 6000.0)
    n = np.array([len(x) for x in s])
    assert n.mean() == pytest.approx(60, abs=1.5) and n.var() == pytest.approx(60, rel=0.2)
    assert all(np.all(np.diff(x) >= 0) and (len(x) == 0 or (x[0] >= 0 and x[-1] < 6000)) for x in s)


def bursts(trains, seed=0, freq=20.0, t_stop=1000.0, **kw):
    k = dict(spikes_per_burst=lambda rng: 4, clear_window_ms=40.0, jitter_ms=0.0, first_onset_ms=10.0) | kw
    return parts.add_bursts(np.random.default_rng(seed), trains, freq, t_stop, **k)


def test_bursts():
    s = bursts([np.array([])] * 1000)
    assert sum(len(x) for x in s) == 20 * 100 * 4           # 20 periods, 10% of 1000 cells, 4 spikes
    spikes = np.sort(np.concatenate(s))
    onsets = 10.0 + 50.0 * np.arange(20)
    for o in onsets:                                        # no jitter: every chosen cell starts together
        assert (np.abs(spikes - o) < 1e-9).sum() == 100
    single = next(x for x in s if len(x) == 4)
    assert np.all((np.diff(single) >= 5) & (np.diff(single) <= 6))
    late = bursts([np.array([])] * 1000, first_onset_ms=35.0, t_stop=1025.0)
    np.testing.assert_allclose(np.sort(np.concatenate(late)) - 25.0, spikes)      # half a period later
    jittered = np.concatenate(bursts([np.array([])] * 1000, jitter_ms=1.0))
    assert (np.abs(jittered - 10.0) < 1e-9).sum() == 0
    assert (np.abs(jittered - 10.0) <= 1.0).sum() == 100


def test_bursts_replace_the_background_around_them():
    dense = [np.arange(0.0, 50.0, 0.5) + 0.25 for _ in range(10)]
    before = [d.copy() for d in dense]
    s = bursts(dense, t_stop=50.0, clear_window_ms=20.0)
    hit = [x for x in s if len(x) != 100]
    assert len(hit) == 1 and all(np.array_equal(a, b) for a, b in zip(dense, before))
    kept = hit[0][np.isclose((hit[0] - 0.25) % 0.5, 0) | np.isclose((hit[0] - 0.25) % 0.5, 0.5)]
    own = np.setdiff1d(hit[0], kept)
    centre = (10.0 + own.max()) / 2
    assert len(own) == 4 and np.all(np.abs(kept - centre) > 10.0)
    assert len(kept) == pytest.approx(60, abs=1)
