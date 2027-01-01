"""Bahadori-Jahromi 2023: constants, equations, the Plant interface, the controller settings and the
measures. `WIRING` is made up to exercise the code: nothing here is a result."""
import json
import math

import numpy as np
import pytest

import adapters.bahadori2023_panels as panels
from adapters.interface import Observation, Plant, SignalNeed, SignalSpec, StimCommand, StimCommandError
from adapters.pairing import Adapter
from controllers.parkinsons.bahadori2023 import bahadori2023_adbs, bahadori2023_cdbs
from controllers.parkinsons.baselines import NoStim
from plants.parkinsons.bahadori2023 import BahadoriPlant, Gaps, Network, dbs_waveform
from plants.parkinsons.bahadori2023 import model as M
from plants.parkinsons.bahadori2023 import params as P

WIRING = dict(a_stn=1.0, b_stn=0.1, a_gp=1.0, b_gp=0.1, a_msn=1.0, b_msn=0.1, e_exc=0.0, e_inh=-80.0, i_ctx=10.0)
FAST = {"gaps": WIRING, "dbs_scale": 10.0, "transient_ms": 50.0}


# ---------------------------------------------------------------- constants and equations

def test_gaps_have_no_defaults():
    with pytest.raises(TypeError):
        Gaps()
    with pytest.raises(ValueError, match="gaps"):
        BahadoriPlant({"state": "pd"})


def test_pd_changes_only_three_strengths():
    n, pd = P.G_SYN["normal"], P.G_SYN["pd"]
    assert {k for k in n if n[k] != pd[k]} == {"gpe_gpe", "d1_gpi", "d2_gpe"}


def test_wiring_matches_table_1():
    nets = [Network(Gaps(**WIRING), "pd", s) for s in range(20)]
    for p, prob in P.P_CONNECT.items():
        W = np.stack([n.W[p] for n in nets])
        assert set(np.unique(W)) == {0.0, P.G_SYN["pd"][p]}
        pre, post = p.split("_")
        pairs = W.size - (len(nets) * P.N[pre] if pre == post else 0)
        assert abs((W > 0).sum() / pairs - prob) < 4 * math.sqrt(prob * (1 - prob) / pairs)
    assert not np.diagonal(nets[0].W["gpe_gpe"]).any()


def test_gating_functions():
    assert M.x_inf(-39.0, *P.STN_KIN["h"][:2]) == 0.5
    assert M.x_inf(-60.0, *P.STN_KIN["h"][:2]) > 0.99      # h inactivates
    assert M.tau_sig(-57.0, P.STN_KIN["h"]) == pytest.approx(1 + 500 / 2)
    assert M.tau_bell(-37.4, P.MSN_CURRENTS["As"]["m"]) == pytest.approx(131.4 / 2)
    assert M.tau_h_as(-38.2) == 1790.0
    assert M.b_inf(0.0) == pytest.approx(0.0) and M.b_inf(1.0) > 0.9
    assert M._rate(0.0) == 1.0 and M._rate(1e-3) == pytest.approx(1.0, abs=1e-3)
    assert M.h_syn(-39.0 + 30.0, P.SYN_GATE["stn"]) == 0.5


def test_sensorimotor_pulse_is_5_ms_every_166():
    t = np.arange(0, 166, 0.01) + 0.005
    i = np.array([M.i_sm(x) for x in t])
    assert set(np.unique(i)) == {0.0, 8.0}
    assert (i > 0).sum() * 0.01 == pytest.approx(5.0, abs=0.02)
    assert t[i > 0][0] == pytest.approx(78.0, abs=0.02)
    np.testing.assert_allclose(panels.input_onsets(0.0, 400.0), [78.0, 244.0])
    np.testing.assert_allclose(panels.input_onsets(100.0, 400.0), [144.0, 310.0])


def test_dbs_waveforms():
    def width(freq, shape):
        period = 1000 / freq
        t = (np.arange(200000) + 0.5) * period / 200000
        return dbs_waveform(t, period, shape).mean() * period
    assert width(130, "width") == pytest.approx(5.0, abs=1e-3)
    assert width(80, "equation") == pytest.approx(5.0, abs=1e-3)
    assert width(130, "equation") == pytest.approx(1000 / 130 - 5, abs=1e-3)
    assert width(130, "biphasic") == pytest.approx(-5 + 1000 / 130 - 5, abs=1e-3)
    assert width(90, "biphasic") == pytest.approx(0.0, abs=1e-3)


# ---------------------------------------------------------------- integration

def test_time_step():
    """Halving dt barely moves the voltages over 10 ms (before spike-time differences build up)."""
    a, b = (Network(Gaps(**WIRING), "pd", 0, dt_ms=dt) for dt in (0.01, 0.005))
    a.step(np.zeros(1000)), b.step(np.zeros(2000))
    assert np.median(np.abs(a.v - b.v)) < 0.1


def test_network_is_seeded_and_bounded():
    runs = [Network(Gaps(**WIRING), "normal", s) for s in (1, 1, 2)]
    out = [n.step(np.zeros(5000)) for n in runs]
    np.testing.assert_array_equal(out[0]["lfp"], out[1]["lfp"])
    assert not np.array_equal(out[0]["lfp"], out[2]["lfp"])
    assert out[0]["lfp"].shape == (3, 50)
    assert (runs[0].s >= 0).all() and (runs[0].s <= 1).all()
    assert runs[0].v.min() > -110 and runs[0].v.max() < 145


def _thalamic_cell(sign, ms=600, dt=0.01):
    """One unconnected thalamic cell under the sensorimotor pulses: spike times and final voltage."""
    v, g, spikes = -65.0, np.array([0.8, 0.1]), []
    for k in range(round(ms / dt)):
        new = M.th_step(v, g, dt, 0.0, 0.0, M.i_sm(k * dt), sign)
        if v < M.SPIKE_MV <= new:
            spikes.append(k * dt)
        v = new
    return spikes, v


def test_thalamic_cell_relays_each_pulse():
    spikes, v = _thalamic_cell(-1.0)
    assert len(spikes) == 4 and all(0 < t - on < 5 for t, on in zip(spikes, panels.input_onsets(0.0, 600.0)))
    assert v < -55


# ---------------------------------------------------------------- the Plant interface

def test_plant_protocol_and_repeatability():
    p = BahadoriPlant(FAST, seed=3)
    assert isinstance(p, Plant)
    first = p.reset()
    assert first.latest("stn_beta_arv") >= 0 and first.t_end_s == 0
    on = StimCommand(frequency_hz=130.0, amplitude=2.0, on=True)
    r = [p.step(0.05, on), p.step(0.05, StimCommand())]
    assert len(r[0].observation.values["stn_lfp"]) == 50 and len(r[0].observation.values["stn_beta_arv"]) == 1
    p.reset()
    again = p.step(0.1, on)
    np.testing.assert_array_equal(again.observation.values["stn_lfp"],
                                  np.concatenate([x.observation.values["stn_lfp"] for x in r]))
    np.testing.assert_allclose(again.pulses.times_s, np.concatenate([x.pulses.times_s for x in r]))
    with pytest.raises(ValueError):
        p.step(0.02, on)
    with pytest.raises(StimCommandError):
        p.step(0.05, StimCommand(amplitude=2.5))


def test_pulse_train_and_energy():
    p = BahadoriPlant({**FAST, "ts_ms": 100}, seed=0)
    p.reset()
    r = p.step(0.2, StimCommand(frequency_hz=130.0, amplitude=2.0, on=True))
    np.testing.assert_allclose(r.pulses.times_s, np.arange(26) / 130, atol=1.1e-5)
    # 26 periods in 0.2 s: mean square = amplitude^2 x duty
    assert r.observation.values["dbs_power"].mean() == pytest.approx(4 * 5 * 0.130, rel=5e-3)


def test_a_pulse_keeps_its_amplitude_across_a_step():
    p = BahadoriPlant(FAST, seed=0)
    p.reset()
    p.step(0.05, StimCommand(frequency_hz=130.0, amplitude=2.0, on=True))
    # pulse 6 starts at 46.15 ms and runs 1.15 ms into the next step; pulse 7 starts at 53.85 ms
    i, pulses = p._current(p._stim.apply(StimCommand(amplitude=1.0)), 5000, p.net.dt)
    assert i[0] == 2.0 and i[100] == 2.0 and i[130] == 0.0
    assert i[390] == 1.0
    assert (pulses[1] == 1.0).all() and pulses[0][0] == pytest.approx(7000 / 130 - 50, abs=0.011)


def test_stimulating_needs_a_scale():
    p = BahadoriPlant({**FAST, "dbs_scale": None}, seed=0)
    p.reset()
    p.step(0.05, StimCommand(on=False))
    with pytest.raises(ValueError, match="dbs_scale"):
        p.step(0.05, StimCommand(on=True))


# ---------------------------------------------------------------- the controller settings

def _act(ctrl, arv):
    spec = SignalSpec("stn_beta_arv", "lfp", 20.0)
    return ctrl.act(Observation(0, 0.05, {"stn_beta_arv": np.array([arv])}, {"stn_beta_arv": spec}))


def test_adbs_is_eq_19_and_20_with_the_clamp():
    need, target = SignalNeed("stn_beta_arv", "lfp"), 0.02
    c = bahadori2023_adbs(need, target)
    c.reset(0)
    assert c.needs.control_period_s == 0.05
    for arv in (0.0, 0.01, 0.02, 0.022, 0.026, 0.05, 0.021):   # any order: the law has no memory
        cmd = _act(c, arv)
        assert cmd.amplitude == pytest.approx(min(max(5 * (arv - target) / target, 0.0), 2.0))
        assert cmd.on and cmd.frequency_hz == 130.0
    twice = bahadori2023_adbs(need, target, amplitude="u_times_i")
    assert _act(twice, 0.022).amplitude == pytest.approx(1.0)
    with pytest.raises(ValueError):
        bahadori2023_adbs(need, 0.0)


def test_pairs_with_the_plant():
    p = BahadoriPlant(FAST, seed=1)
    for c in (NoStim(control_period_s=0.05), bahadori2023_cdbs(), bahadori2023_adbs(panels.NEED, 1e-3)):
        trace = Adapter(c, p).run(0.1, seed=1)
        assert len(trace.signal("stn_beta_arv")) == 2


# ---------------------------------------------------------------- measures

def test_reliability_counts_missed_and_bad():
    # windows [10, 20) and [20, 30), two cells: hit, missed / hit, bad; spikes outside don't count
    t, cell = np.array([1, 12, 21, 22, 25, 35, 50.0]), np.array([0, 0, 1, 1, 0, 0, 1])
    assert panels.reliability(t, cell, np.array([10.0, 20.0, 30.0]), 2) == pytest.approx(1 / 2)


def test_both_efficiency_measures():
    off = np.array([2.0, 4.0])
    eq_24, suppression = panels.efficiency(off, off * 0.25, 0.5)
    assert eq_24 == pytest.approx(50.0) and suppression == pytest.approx(150.0)


def test_peak_and_band():
    t = np.arange(4000) / 1000
    f, p = panels.spectrum(np.sin(2 * np.pi * 20 * t))
    assert panels.peak_hz(f, p) == 20.0 and panels.beta_power(f, p) == pytest.approx(0.5, rel=1e-2)


def _paper_like(config, state, controller, seed, **kw):
    """Stands in for `simulate`: closer to the printed values the closer the A rates are to 1."""
    miss = sum(abs(math.log(config["gaps"][k])) for k in ("a_stn", "a_gp", "a_msn")) / 10
    r = {f"{p}_rate": v * (1 + miss) for p, v in panels.RATES[state].items()}
    r |= {f"{p}_peak": 20.0 for p in ("stn", "gpe", "gpi")}
    r["stn_beta"] = 1.0 if state == "pd" else 0.1
    if "dbs_scale" in config:
        r["stn_rate"] = 130.0 if config["dbs_scale"] >= 30 else 19.0
    return r


def test_search_runs_its_fixed_budget_and_improves():
    kw = dict(n_random=20, n_per_round=10, n_keep=3, run_s=1.0, transient_ms=0.0, seed=0, workers=2,
              simulate_fn=_paper_like)
    a, b = panels.calibrate(n_rounds=0, **kw), panels.calibrate(n_rounds=3, **kw)
    assert len(b["candidates"]) == 3 and b["candidates"][0]["loss"] <= a["candidates"][0]["loss"]
    assert b["candidates"][0]["dbs_scale"] == 30.0
    for k, (lo, hi) in panels.BOUNDS.items():
        assert lo <= b["candidates"][0]["gaps"][k] <= hi


def test_interrupted_search_resumes_to_the_same_answer(tmp_path):
    kw = dict(n_random=12, n_rounds=2, n_per_round=6, n_keep=2, run_s=1.0, transient_ms=0.0, workers=2)
    whole = panels.calibrate(seed=0, simulate_fn=_paper_like, **kw)
    calls, seen = [], []

    def dies(*a, **k):
        calls.append(1)
        if len(calls) > 30:
            raise KeyboardInterrupt
        return _paper_like(*a, **k)

    log = tmp_path / "log.jsonl"
    with pytest.raises(KeyboardInterrupt):
        panels.calibrate(seed=0, simulate_fn=dies, log_path=log, **kw)
    with log.open("a") as f:
        f.write('{"id": "candidate 9')       # cut off mid-write
    n_before = len(log.read_text().splitlines()) - 2
    calls.clear()

    def counts(*a, **k):
        calls.append(1)
        return _paper_like(*a, **k)

    again = panels.calibrate(seed=0, simulate_fn=counts, log_path=log, progress=lambda *a: seen.append(a), **kw)
    assert again == whole
    assert n_before > 5 and len(calls) <= 2 * (24 - n_before) + 2 * len(panels.DBS_SCALES)
    assert seen[-1] == (26, 26)
    with pytest.raises(ValueError, match="another search"):
        panels.calibrate(seed=1, simulate_fn=_paper_like, log_path=log, **kw)


def test_search_skips_what_makes_the_plant_blow_up(tmp_path):
    def fragile(config, state, controller, seed, **kw):
        if config["gaps"]["a_stn"] > 1.0:
            raise ZeroDivisionError
        if config.get("dbs_scale") == 1.0:
            raise FloatingPointError
        return _paper_like(config, state, controller, seed, **kw)

    log = tmp_path / "log.jsonl"
    out = panels.calibrate(n_random=20, n_rounds=0, n_per_round=0, n_keep=2, run_s=1.0, transient_ms=0.0, seed=0,
                           workers=2, simulate_fn=fragile, log_path=log)
    rows = [json.loads(ln) for ln in log.read_text().splitlines()[1:]]
    skipped = [r for r in rows if "skipped" in r]
    assert 0 < len(skipped) < 20 and all(r["gaps"]["a_stn"] > 1.0 and r["value"] == 10 * panels.MISS_CAP for r in skipped)
    assert all(c["dbs_scale"] == 30.0 and c["gaps"]["a_stn"] <= 1.0 for c in out["candidates"])


def test_scales_cover_the_window_a_coarse_list_misses():
    s = panels.DBS_SCALES
    assert list(s) == sorted(s) and max(b - a for a, b in zip(s, s[1:]) if 30 <= a < 100) == 5


def test_loss_is_zero_on_the_printed_values():
    normal = {"stn_rate": 12, "gpe_rate": 60, "gpi_rate": 20, "stn_beta": 0.1}
    pd = {"stn_rate": 19, "gpe_rate": 32, "gpi_rate": 28, "stn_beta": 1.0, "stn_peak": 20, "gpe_peak": 20, "gpi_peak": 20}
    assert panels.loss(normal, pd) == 0.0
    assert panels.loss({**normal, "stn_beta": 1.0}, pd) == pytest.approx(1.0)


def test_panels_refuse_to_run_without_gap_values(tmp_path):
    with pytest.raises(FileNotFoundError, match="calibrate"):
        panels.baseline({"gaps_file": str(tmp_path / "none.yaml"), "n_sims": 1, "run_s": 1.0}, 0)


def test_panels_run_end_to_end():
    c = {**FAST, "run_s": 0.35, "n_sims": 1, "freqs_hz": [80, 160]}
    b, d, f = panels.baseline(c, 0), panels.dbs(c, 0), panels.frequency(c, 0)
    assert "pd_stn_rate" in b["features"]["x"] and "energy_rank_corr" in f["derived"]["x"]
    v = dict(zip(d["features"]["x"], d["features"]["y"]))
    assert v["cdbs_energy_pct"] == 100.0 and 0 <= v["adbs_energy_pct"] <= 100.5
