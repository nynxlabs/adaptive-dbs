"""Network structure against the spec, determinism, stimulation, and a short smoke run."""
import numpy as np
import pytest

from plants.parkinsons.kumaravelu2016 import build, simulate, stn
from plants.parkinsons.kumaravelu2016.dbs import PulseTrain
from plants.parkinsons.kumaravelu2016.network import OFFSET, connectivity
from plants.parkinsons.kumaravelu2016.params import POPULATIONS


@pytest.mark.parametrize("mode", ["paper", "random"])
def test_fan_in_matches_spec(mode):
    w = connectivity(np.random.default_rng(3), mode)
    fan_in = {  # syn.* items: inputs per postsynaptic cell
        "th_rs": 1, "fsi_rs": 4, "rs_fsi": 4, "rs_dstr": 1, "rs_idstr": 1, "dstr_dstr": 3, "idstr_idstr": 4,
        "rs_stn": 2, "gpe_stn": 2, "gpe_gpe": 2, "idstr_gpe": 10, "gpe_gpi": 2, "dstr_gpi": 10, "gpi_th": 1,
    }
    for name, k in fan_in.items():
        assert (w[name].sum(axis=1) == k).all(), name
    for name in ("dstr_dstr", "idstr_idstr", "gpe_gpe"):  # no self-connections
        assert np.diag(w[name]).sum() == 0, name
    for name in ("stn_gpe", "stn_gpi"):  # conn.gp_stn_receivers: 5 cells get 2 STN inputs, 5 get none
        rows = w[name].sum(axis=1)
        assert sorted(rows) == [0] * 5 + [2] * 5, name


def test_paper_wiring_reaches_every_stn_cell():
    w = connectivity(np.random.default_rng(0), "paper")
    assert (w["stn_gpe"].sum(axis=0) == 1).all() and (w["stn_gpi"].sum(axis=0) == 1).all()


def test_states_set_table11_values():
    h, p = build({"state": "healthy"}, 0), build({"state": "pd"}, 0)
    assert (h.state_params["gcostr_direct"], h.state_params["gm"], h.state_params["ggege"]) == (0.07, 2.6, 0.125)
    assert (p.state_params["gcostr_direct"], p.state_params["gm"], p.state_params["ggege"]) == (0.026, 1.5, 0.5)
    assert np.all(p.g["rs_dstr"] == 0.026) and np.all(p.g["rs_idstr"] == 0.07) and np.all(p.g["gpe_gpe"] == 0.5)
    for name, mean in (("stn_gpe_ampa", 0.15), ("stn_gpe_nmda", 0.001), ("stn_gpi", 0.15)):
        g = p.g[name]
        assert np.all((g >= 0.5 * mean) & (g <= 1.5 * mean)), name  # gap.stn_gp_uniform_range


def test_unknown_config_key_is_an_error():
    with pytest.raises(KeyError):
        build({"stat": "pd"}, 0)


def test_pulse_train_130hz():
    pt = PulseTrain(1, 300.0, 0.3)
    pt.configure({"freq_hz": 130.0}, 0.0)
    t = np.arange(10000) * 0.01  # 100 ms
    i = pt.current(t, 0.01)[:, 0]
    onsets = np.flatnonzero(np.diff(np.concatenate([[0.0], i])) > 0)
    assert len(onsets) == 13 and i.max() == 300.0
    assert (i > 0).sum() == 13 * 30  # 0.3 ms = 30 steps per pulse
    np.testing.assert_allclose(np.diff(onsets) * 0.01, 1000 / 130, atol=0.011)


def test_pulse_train_keeps_phase_across_steps():
    a, b = PulseTrain(1, 300.0, 0.3), PulseTrain(1, 300.0, 0.3)
    a.configure({"freq_hz": 130.0}, 0.0)
    b.configure({"freq_hz": 130.0}, 0.0)
    t = np.arange(20000) * 0.01
    whole = a.current(t, 0.01)
    b.configure({"freq_hz": 130.0}, 100.0)  # a second step() call with the same frequency
    split = np.concatenate([b.current(t[:10000], 0.01), b.current(t[10000:], 0.01)])
    np.testing.assert_array_equal(whole, split)


def test_shapes_and_determinism():
    cfg = {"state": "pd", "n_networks": 2, "record_v": True, "record_every_ms": 1.0}
    o1 = build(cfg, 7).step(40.0)
    o2 = build(cfg, 7).step(40.0)
    for p in POPULATIONS:
        for k in ("t", "net", "cell"):
            np.testing.assert_array_equal(o1["spikes"][p][k], o2["spikes"][p][k])
        assert o1["v"][p].shape == (40, 2, 10)
        np.testing.assert_array_equal(o1["v"][p], o2["v"][p])
    assert o1["t_end_ms"] == pytest.approx(40.0)


def test_reset_replays_the_same_run():
    plant = build({"state": "healthy"}, 11)
    a = plant.step(30.0)
    plant.reset()
    b = plant.step(30.0)
    for p in POPULATIONS:
        np.testing.assert_array_equal(a["spikes"][p]["t"], b["spikes"][p]["t"])


def test_different_seeds_differ():
    w1 = build({}, 1).W["fsi_rs"]
    w2 = build({}, 2).W["fsi_rs"]
    assert not np.array_equal(w1, w2)


def test_smoke_200ms_finite_with_dbs():
    plant = build({"state": "pd", "n_networks": 2}, 0)
    out = plant.step(100.0)
    out2 = plant.step(100.0, {"dbs": {"freq_hz": [0.0, 130.0]}, "ctx": {"freq_hz": 1.0}})
    for group in plant.st.values():
        for arr in group.values():
            assert np.all(np.isfinite(arr))
    assert out2["t_start_ms"] == pytest.approx(100.0) and out2["t_end_ms"] == pytest.approx(200.0)
    stn_sp = out2["spikes"]["stn"]
    # claim.dbs_one_spike_per_pulse: 130 Hz for 100 ms = 13 pulses -> about 13 spikes per STN cell
    per_cell = np.bincount(stn_sp["cell"][stn_sp["net"] == 1], minlength=10)
    assert np.all(np.abs(per_cell - 13) <= 1), per_cell
    # the cortical pulse at t = 100 ms makes every RS cell fire (supra-threshold, ctxstim.pulse)
    rs = out2["spikes"]["rs"]
    assert set(rs["cell"][(rs["t"] < 105.0)]) == set(range(10))


def test_simulate_helper_outputs():
    res = simulate({"state": "healthy"}, 3, 60.0, transient_ms=20.0)
    assert set(res["rates"]) == set(POPULATIONS)
    assert res["rates"]["gpi"].shape == (1, 10)
    assert res["signal"]["gpi"].shape == (1, 60) and res["signal_fs_hz"] == 1000.0
    assert len(res["spike_times"]["stn"]) == 1 and len(res["spike_times"]["stn"][0]) == 10
    assert all(np.all(t >= res["t0_ms"]) for t in res["spike_times"]["gpe"][0])


def test_isolated_stn_fires_2_to_10_hz():
    """stn.spontaneous (§2.3), with the adopted calcium reading of the Table 5 gates (gap.stn_ca_gates)."""
    dt, v = 0.01, np.full((1, 10), -65.0) + np.linspace(-5, 5, 10)
    st = stn.init_state(v, "calcium")
    zero = np.zeros((1, 10))
    count = np.zeros((1, 10))
    for i in range(int(2000 / dt)):
        v0 = st["v"]
        stn.advance(st, zero, zero, dt, "calcium")
        if i * dt >= 500:
            count += (v0 < -20) & (st["v"] >= -20)
    rate = count / 1.5
    assert np.all((rate >= 2) & (rate <= 10)), rate


def test_candidates_are_off_by_default_and_do_what_the_ledger_says():
    from plants.parkinsons.kumaravelu2016.params import SYNAPSES, make_config, synapses_for
    assert synapses_for(make_config({})) == SYNAPSES  # the faithful table
    a = synapses_for(make_config({"candidate_alpha_no_tau": True}))  # cand.alpha_no_tau
    assert a["th_rs"]["gbar"] == pytest.approx(0.43 * 5) and a["gpe_stn"]["gbar"] == 0.3
    g = synapses_for(make_config({"candidate_syn_scale": "g_only"}))  # cand.syn_g_only
    assert all(s["gbar"] == 1.0 for s in g.values())
    k = synapses_for(make_config({"candidate_kinetics": "text"}))  # cand.prose_kinetics
    assert (k["gpe_stn"]["tau_r"], k["gpe_stn"]["tau_d"]) == (1.1, 7.8)
    assert k["stn_gpi"]["kernel"] == "biexp" and k["stn_gpi"]["td"] == 1.5
    assert SYNAPSES["stn_gpi"]["kernel"] == "alpha"  # the module table is never mutated


def _leaves(d, b):
    """Every array of a nested dict of (B, ...) arrays, at network b."""
    for k in sorted(d):
        v = d[k]
        if isinstance(v, dict):
            yield from _leaves(v, b)
        elif isinstance(v, np.ndarray) and v.ndim and v.shape[0] > b:
            yield k, v[b]


def test_seed_streams_repeat_the_same_networks():
    """With seed_streams = n, network b + n is network b again: wiring, conductances, initial state."""
    p = build({"state": "pd", "n_networks": 4, "seed_streams": 2}, 7)
    for b in (0, 1):
        for d in (p.W, p.g, p.st):
            for (k, x), (_, y) in zip(_leaves(d, b), _leaves(d, b + 2)):
                np.testing.assert_array_equal(x, y, err_msg=k)
    # and the first n networks are the ones built without seed_streams
    q = build({"state": "pd", "n_networks": 2}, 7)
    for b in (0, 1):
        for d_p, d_q in ((p.W, q.W), (p.g, q.g), (p.st, q.st)):
            for (k, x), (_, y) in zip(_leaves(d_p, b), _leaves(d_q, b)):
                np.testing.assert_array_equal(x, y, err_msg=k)


def _pulses(calls, dt=0.01):
    """(onset ms, width in steps) of every pulse of one train over [(duration ms, frequency[, pulse
    width ms]), ...], configured call by call as Plant.step() does."""
    pt, n0, x = PulseTrain(1, 300.0, 0.3), 0, []
    for ms, hz, *width in calls:
        n = int(round(ms / dt))
        pt.configure({"freq_hz": hz, "width_ms": width[0] if width else 0.3}, n0 * dt)
        x.append(pt.current((n0 + np.arange(n)) * dt, dt)[:, 0] > 0)
        n0 += n
    d = np.diff(np.concatenate([[0], np.concatenate(x).astype(int), [0]]))
    on, off = np.flatnonzero(d > 0), np.flatnonzero(d < 0)
    return [(round(a * dt, 2), int(b - a)) for a, b in zip(on, off)]


@pytest.mark.parametrize("change_ms, last_onset", [
    (100.0, 100.0),  # the 10 Hz pulse is due exactly at the change
    (100.1, 100.0),  # it started 0.1 ms before the change
])
def test_frequency_change_keeps_the_pulse_due_or_in_progress(change_ms, last_onset):
    """dbs.onset -> gap.dbs_onset: every pulse up to the change is delivered whole, and the next one
    comes one new period after the last onset."""
    got = _pulses([(change_ms, 10.0), (200.0 - change_ms, 50.0)])
    want = [0.0] + [t for t in np.arange(last_onset, 200.0, 20.0) if t < 200.0]
    assert [t for t, _ in got] == pytest.approx(want, abs=0.011)
    assert all(29 <= w <= 30 for _, w in got)


def test_frequency_change_one_step_after_an_onset_between_steps():
    """130 Hz: the pulse due at 7.692 ms starts on the 7.70 ms step. A change at 7.70 ms, before
    that step runs, must not lose it."""
    got = _pulses([(7.7, 130.0), (42.3, 50.0)])
    assert [t for t, _ in got] == pytest.approx([0.0, 7.7, 27.7, 47.7], abs=0.011)


def test_frequency_change_long_after_a_pulse_keeps_the_phase():
    assert [t for t, _ in _pulses([(150.0, 10.0), (200.0, 5.0)])] == pytest.approx([0.0, 100.0, 300.0], abs=0.011)


def test_faster_frequency_when_the_next_pulse_is_overdue_pulses_at_once():
    assert [t for t, _ in _pulses([(60.0, 10.0), (60.0, 50.0)])] == pytest.approx([0.0, 60.0, 80.0, 100.0], abs=0.011)


def test_frequency_and_width_change_together_leaves_a_finished_pulse_off():
    """The 0.3 ms pulse at 100.0 ms is over at 100.5; asking for 1 ms pulses then must not restart it."""
    got = _pulses([(100.5, 10.0), (30.0, 50.0, 1.0)])
    assert [t for t, _ in got] == pytest.approx([0.0, 100.0, 120.0], abs=0.011)
    assert [w for _, w in got] == [30, 30, 100]


def test_pulse_due_at_the_change_survives_round_off():
    """60 Hz: the pulse due at the change at 250.0 ms is computed a hair later than the clock says."""
    got = _pulses([(250.0, 60.0), (30.0, 40.0)])
    assert got[-2:] == [(250.0, 30), (275.0, 30)]
