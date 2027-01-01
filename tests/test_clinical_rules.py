"""The clinical adaptive-DBS rules: each printed setting, the laws on made-up beta signals, the
readouts, burst counting, and the whole comparison on a synthetic LFP (not a model of anything)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from adapters.beta_bursts import common_threshold, dc_correct, find_bursts
from adapters.clinical_lfp import AmplitudeOnly, BetaStream, OnLfp
from adapters.interface import (
    Observation,
    PlantCapabilities,
    Pulses,
    SignalNeed,
    SignalSpec,
    StepResult,
    StimLimits,
    StimParam,
    StimState,
)
from adapters.scenarios import clinical_rules as cr
from controllers.parkinsons import brontestewart2020, little2013
from controllers.parkinsons.baselines.pi import ProportionalController
from controllers.parkinsons.brontestewart2020.dual_threshold import RAMP_UP_PER_S
from controllers.parkinsons.little2013.ramped_threshold import RAMP_S

NEED = SignalNeed("beta", "uV")
DT = 0.01
FS = 2000.0


def obs(v):
    return Observation(0.0, DT, {"beta": np.array([] if v is None else [v])}, {"beta": SignalSpec("beta", "uV", 100.0)})


def little(delay_s=0.03, **kw):
    return little2013.RampedThreshold(NEED, 1.0, amplitude=2.0, ramp_s=RAMP_S, delay_s=delay_s, control_period_s=DT, **kw)


def amps(ctrl, betas):
    return np.array([ctrl.act(obs(b)).amplitude for b in betas])


# ---------------------------------------------------------------- Little 2013


def test_ramped_threshold_delay_and_linear_ramps():
    a = amps(little(), [2.0] * 50 + [0.5] * 50)
    assert np.all(a[:3] == 0) and a[3] == pytest.approx(2.0 / 25)      # 30 ms after the crossing
    assert np.allclose(np.diff(a[2:28]), 2.0 / 25)                     # linear, 25 steps = 250 ms
    assert np.allclose(a[27:53], 2.0)                                  # held while above
    assert a[53] == pytest.approx(2.0 - 2.0 / 25) and np.all(a[78:] == 0)


def test_time_on_counts_250_ms_of_ramp_per_block():
    a = amps(little(delay_s=0.0), [2.0] * 100 + [0.5] * 100)
    assert np.sum(a > 0) * DT == pytest.approx(1.0 + RAMP_S, abs=1.5 * DT)   # the ramp ends on a grid step


def test_a_crossing_in_mid_ramp_turns_round():
    a = amps(little(delay_s=0.0), [2.0] * 10 + [0.5] * 20)
    assert a.max() == pytest.approx(0.8) and a[19] == 0


def test_no_sample_keeps_the_last_decision():
    a = amps(little(delay_s=0.0), [2.0] * 30 + [None] * 10)
    assert np.allclose(a[-10:], 2.0)


def test_ramped_threshold_refuses_a_delay_off_the_grid():
    with pytest.raises(ValueError, match="whole number"):
        little(delay_s=0.035)


def test_reset_starts_over():
    c = little()
    first = amps(c, [2.0] * 20)
    c.reset(0)
    assert np.array_equal(first, amps(c, [2.0] * 20))


# ---------------------------------------------------------------- Little 2016


def test_bilateral_sides_are_independent():
    both = little2013.Bilateral(little(), little())
    both.reset((0, 1))
    seq = [2.0] * 30
    out = [both.act((obs(b), obs(0.5))) for b in seq]
    assert np.array_equal([left.amplitude for left, _ in out], amps(little(), seq))
    assert all(right.amplitude == 0 for _, right in out)
    c = little()
    with pytest.raises(ValueError):
        little2013.Bilateral(c, c)


def test_shared_band_holds_both_peaks():
    assert little2013.shared_band(18.0, 22.0, 3.0) == (20.0, 3.0)
    with pytest.raises(ValueError):
        little2013.shared_band(15.0, 25.0, 3.0)


# ---------------------------------------------------------------- Bronte-Stewart 2020


def test_dual_threshold_levels_and_printed_ramps():
    assert brontestewart2020.dual_thresholds(4.0, 2.0) == (3.0, 4.0)
    with pytest.raises(ValueError):
        brontestewart2020.dual_thresholds(2.0, 4.0)
    c = brontestewart2020.dual_threshold(NEED, beta_at_min=4.0, beta_at_max=2.0, amp_min=1.0, amp_max=2.0, control_period_s=DT)
    a = amps(c, [5.0] * 200 + [3.5] * 50 + [1.0] * 200)
    assert a[199] == pytest.approx(1.5)          # 0.1 mA per 0.4 s up
    assert np.allclose(a[199:250], a[199])       # holds between the thresholds
    assert a[-1] == pytest.approx(1.25)          # 0.1 mA per 0.8 s down
    assert np.allclose(amps(c, [5.0] * 800)[-1], 2.0)


# ---------------------------------------------------------------- readouts


def test_stream_amplitude_of_a_sine():
    x = 3.0 * np.sin(2 * np.pi * 26 * np.arange(int(4 * FS)) / FS)
    kw = dict(window_s=1.0, order=2)
    assert BetaStream(FS, 26, 3, **kw).push(x) == pytest.approx(3.0 * 2 / np.pi, rel=0.01)
    assert BetaStream(FS, 26, 3, **kw).push(np.sin(2 * np.pi * 60 * np.arange(8000) / FS)) < 0.01


def test_stream_in_pieces_equals_the_whole_and_is_causal():
    x = np.random.default_rng(0).normal(size=5000)
    whole = BetaStream(FS, 26, 3, window_s=0.4, order=2).series(x)
    s = BetaStream(FS, 26, 3, window_s=0.4, order=2)
    parts = np.concatenate([s.series(p) for p in np.array_split(x, 37)])
    assert np.allclose(parts, whole, rtol=1e-9, equal_nan=True)
    assert np.isnan(whole[:799]).all() and np.isfinite(whole[799:]).all()
    assert np.allclose(BetaStream(FS, 26, 3, window_s=0.4, order=2).series(x[:3000]), whole[:3000], equal_nan=True)


def test_on_lfp_calls_the_law_at_its_own_period():
    law = ProportionalController(SignalNeed("p", "mV"), 0.0, param=StimParam.AMPLITUDE, kp=2.0, u_min=1.0, u_max=3.0,
                                 u0=1.0, control_period_s=1.0)
    c = OnLfp(AmplitudeOnly(law), BetaStream(FS, 26, 2, window_s=1.0, order=2),
              SignalNeed("lfp", "mV"), control_period_s=0.02)
    spec = {"lfp": SignalSpec("lfp", "mV", FS)}
    x = np.sin(2 * np.pi * 26 * np.arange(8000) / FS).reshape(200, 40)
    a = np.array([c.act(Observation(0, 0.02, {"lfp": p}, spec)).amplitude for p in x])
    assert set(np.flatnonzero(np.diff(a)) + 1) <= {50, 100, 150}
    assert a[0] == 1.0 and a[-1] == pytest.approx(1 + 4 / np.pi, abs=0.03)     # a rectified sine averages 2 / pi
    assert c.values[0] is None and len(c.values) == 4


# ---------------------------------------------------------------- bursts (Tinkhauser 2017)


def test_burst_durations_and_windows():
    x = np.zeros(1000)
    for start, n in ((100, 15), (300, 60), (500, 250), (800, 20)):   # 75 ms, 300 ms, 1250 ms, 100 ms
        x[start:start + n] = 1.0 + start / 1000
    b = find_bursts(x, 200.0, 0.5)
    assert np.allclose(b.durations_s, [0.3, 1.25, 0.1]) and b.peak[0] == pytest.approx(1.3)
    assert np.allclose(b.histogram_pct()[[0, 2, 8]], 100 / 3) and b.rate_per_s == pytest.approx(0.6)
    cut = np.ones(400)
    cut[100:200] = 0
    assert len(find_bursts(cut, 200.0, 0.5).durations_s) == 0        # cut by both ends
    assert np.isnan(find_bursts(np.zeros(100), 200.0, 0.5).mean_duration_s)


def test_common_threshold_and_dc_correction():
    assert common_threshold([np.arange(101.0), np.arange(101.0) * 3], 75) == pytest.approx(150.0)
    x = np.sin(2 * np.pi * np.arange(4000) / 200.0) + 5.0
    assert abs(dc_correct(x, 200.0, 2.0)[400:-400].mean()) < 0.01


# ---------------------------------------------------------------- the comparison on a synthetic LFP


class Synthetic:
    """26 Hz noise bursts whose size falls with amplitude, `lag_s` behind it; a narrower `band_hz` makes the
    bursts longer. A test signal, not a model."""

    def __init__(self, seeds, lag_s=1.0, band_hz=4.0):
        from scipy.signal import butter, sosfilt
        sos = butter(2, [26 - band_hz / 2, 26 + band_hz / 2], btype="bandpass", fs=FS, output="sos")
        self.x = np.stack([sosfilt(sos, np.random.default_rng(s).normal(size=int(40 * FS))) for s in seeds])
        self.gain, self.i, self.lag_s = np.ones(len(seeds)), 0, lag_s

    def _take(self, n, amp):
        target = 1 / (1 + amp ** 2)
        g = target[:, None] + (self.gain - target)[:, None] * np.exp(-np.arange(1, n + 1) / FS / self.lag_s)
        self.gain = g[:, -1]
        lfp = self.x[:, self.i:self.i + n] * g + 1e-4
        self.i += n
        return {"lfp": lfp, "beta": np.abs(lfp).mean(1)}

    def start(self):
        return self._take(4040, np.zeros(len(self.x)))

    def step(self, amp):
        return self._take(40, amp)


def batch(make, seeds, duration_s):
    pairs = [(c, s) for c in make for s in seeds]
    sim = Synthetic([s for _, s in pairs])
    recs = cr.run_batch(sim.start, sim.step, [make[c]() for c, _ in pairs], duration_s)
    return dict(zip(pairs, recs, strict=True))


@pytest.fixture(scope="module")
def cal():
    d = cr.CLINICAL_DEFAULTS
    amp = {"off": 0.0, "vmin": d["amp_min_mA"], "vmax": d["amp_max_mA"]}
    r = batch({k: (lambda v=v: cr.Constant(v, 0.02)) for k, v in amp.items()}, (0, 1), 10.0)
    return cr.calibrate(*([r[c, s] for s in (0, 1)] for c in amp))


def test_calibration_reads_the_signal(cal):
    assert cal["centre_hz"] == pytest.approx(26, abs=2)
    assert cal["beta_off"] > cal["beta_at_min"] > cal["beta_at_max"] > 0


def test_threshold_choice_and_its_finer_pass():
    t = {0.7: [0.9, 0.8], 1.0: [0.6, 0.7], 1.3: [0.4, 0.44], 1.6: [0.1, 0.2]}
    assert cr.choose_threshold(t)["multiple"] == 1.3
    assert cr.refine(t) == [1.05, 1.1, 1.15, 1.2, 1.25]
    assert cr.refine({0.7: [0.3], 1.0: [0.2]}) == []


def test_threshold_search_end_to_end(cal):
    seeds = (0, 1)

    def pass_(levels):
        r = batch({m: (lambda m=m: cr.ladder(cal, [m])[m]) for m in levels}, seeds, 10.0)
        return {m: [cr.time_on(r[m, s], 2.0) for s in seeds] for m in levels}
    coarse = pass_(cr.CLINICAL_DEFAULTS["ladder"])
    on = [np.mean(v) for v in coarse.values()]
    assert on[0] > 0.5 > on[-1]
    both = {**coarse, **pass_(cr.refine(coarse))}
    first, second = cr.choose_threshold(coarse)["time_on"], cr.choose_threshold(both)["time_on"]
    assert abs(second - 0.5) <= abs(first - 0.5) and abs(second - 0.5) < 0.05


def test_replay_ignores_the_beta_and_uses_every_trace_once():
    r = cr.Replay([0.5, 1.0, 2.0], 0.02)
    assert [r.act(obs(b)).amplitude for b in (9.0, 0.0, None, 5.0)] == [0.5, 1.0, 2.0, 2.0]
    r.reset(0)
    assert r.act(obs(0.0)).amplitude == 0.5
    assert cr.next_seed([3, 1, 2]) == {1: 2, 2: 3, 3: 1}
    with pytest.raises(ValueError):
        cr.next_seed([1])


@pytest.mark.parametrize(("lag_s", "band_hz", "feedback"), [(0.05, 0.4, True), (1.0, 4.0, False)])
def test_a_replay_finds_feedback_only_where_there_is_some(cal, lag_s, band_hz, feedback):
    """Long bursts and a fast response: Little's rule catches them, its amplitudes played blind don't. A
    response slower than the bursts: catching them gains nothing."""
    seeds = tuple(range(20, 32))

    def run(controllers):
        sim = Synthetic(seeds, lag_s, band_hz)
        return cr.run_batch(sim.start, sim.step, controllers, 20.0)
    off = run([cr.Constant(0.0, 0.02) for _ in seeds])
    level = np.mean([np.nanmean(cr._after_onset(r, cr.amplitude_stream(cr._cfg(None), cal["centre_hz"]),
                                                cr._cfg(None), 2.0)) for r in off])
    rule = dict(zip(seeds, run([cr.little(cal, 0.8 * level) for _ in seeds]), strict=True))
    after = cr.next_seed(seeds)
    blind = dict(zip(seeds, run([cr.Replay(rule[after[s]]["amplitude"], 0.02) for s in seeds]), strict=True))
    for s in seeds:
        assert np.array_equal(blind[s]["amplitude"], rule[after[s]]["amplitude"])
    beta = [np.mean([r[s]["beta_arv"][100:].mean() for s in seeds]) for r in (rule, blind)]
    gain = (beta[1] - beta[0]) / np.mean([r["beta_arv"][100:].mean() for r in off])
    assert gain > 0.05 if feedback else abs(gain) < 0.05


def test_constant_at_the_same_power():
    amps, supp = [0.0, 1.0, 2.0, 3.0], [0.0, 10.0, 50.0, 60.0]
    for how in ("pchip", "linear"):
        assert cr.constant_at(amps, supp, 2.0, how) == pytest.approx(50.0)
        assert np.isnan(cr.constant_at(amps, supp, 3.1, how))
    assert cr.constant_at(amps, supp, 1.5, "linear") == pytest.approx(30.0)


SHORT = {"settle_s": 4.0, "windows_s": ((4.0, 9.0), (9.0, 14.0), (14.0, 20.0))}   # the synthetic signal is 40 s long


def test_whole_comparison_runs_and_scores(cal):
    seeds = (10, 11, 12)
    make = {c: (lambda c=c: cr.make_rules(cal, 0.7)[c]) for c in cr.LABELS}
    make["const_1.75"] = lambda: cr.Constant(1.75, 0.02)
    r = batch(make, seeds, 14.0)
    per_seed = [cr.measures({c: r[c, s] for c in make}, cal["centre_hz"], SHORT) for s in seeds]
    for m in per_seed:
        assert m["off"]["suppression_pct"] == 0 and m["open_loop"]["power_pct"] == pytest.approx(100)
        assert m["open_loop"]["power_uW"] == pytest.approx(0.5e3 * 2.5 ** 2 * 130 * 60e-6)
        assert 0 < m["little"]["time_on"] < 1
        for c in cr.constants():      # a constant is its own reference
            assert m[c]["gain_over_constant"] == pytest.approx(0, abs=1e-9)
        # one between the grid points shows the size of the interpolation error on a smooth curve
        assert abs(m["const_1.75"]["gain_over_constant"]) < 2
        assert m["off"]["burst_rate_per_s"] > 0
        # two halves of the scored time: beta and power average to the whole; a window past the end is left out
        for k in ("beta_mean", "power_uW"):
            halves = [m["little"][f"{k}@{w}"] for w in ("4-9s", "9-14s")]
            assert np.mean(halves) == pytest.approx(m["little"][k]) and halves[0] != halves[1]
        assert m["const_2"]["gain_over_constant@9-14s"] == pytest.approx(0, abs=1e-9)
        assert not any("14-20s" in k for k in m["little"])
    for s in seeds:
        assert r["little", s]["amplitude"].max() <= 2.5
        for c in ("dual", "dual_high"):
            a = r[c, s]["amplitude"]
            assert a.min() >= 1.1 - 1e-12 and a.max() <= 3.0 + 1e-12
        assert np.abs(np.diff(r["dual", s]["amplitude"])).max() <= RAMP_UP_PER_S * 0.02 + 1e-12
        assert r["dual", s]["amplitude"][0] < 1.2 and r["dual_high", s]["amplitude"][0] > 2.9
    out = cr.summarize(per_seed)
    assert out["measures"]["little"]["gain_over_constant"]["n"] == 3
    assert len(out["paired"]["power_pct"]) == 4


def test_a_stopped_batch_goes_on_as_if_it_never_stopped(cal):
    import copy
    import pickle
    seeds = (10, 11)

    def controllers():
        return [cr.make_rules(cal, 0.7)[c] for c in cr.LABELS for _ in seeds]
    copies = [s for _ in cr.LABELS for s in seeds]
    sim = Synthetic(copies)
    whole = cr.run_batch(sim.start, sim.step, controllers(), 6.0)

    class Stop(Exception):
        pass
    saved = {}

    def after(k, snapshot):
        if k == 187:                         # in the middle of ramps
            saved.update(run=pickle.dumps(snapshot()), sim=copy.deepcopy(sim))
            raise Stop
    sim = Synthetic(copies)
    with pytest.raises(Stop):
        cr.run_batch(sim.start, sim.step, controllers(), 6.0, after=after)
    on = saved["sim"]
    state = pickle.loads(saved["run"])
    rest = cr.run_batch(on.start, on.step, controllers(), 6.0, state=state)
    for a, b in zip(whole, rest, strict=True):
        for k in a:
            assert np.array_equal(a[k], b[k]), k
    with pytest.raises(ValueError, match="another length"):
        cr.run_batch(on.start, on.step, controllers(), 7.0, state=state)


class SyntheticPlant:
    """`Synthetic` behind the `Plant` interface: amplitude only, as Fleming 2020's circuit."""

    capabilities = PlantCapabilities(
        stim=StimLimits(amplitude=(0.0, 3.0), amplitude_units="mA"), min_step_s=0.02,
        signals=(SignalSpec("lfp", "mV", FS), SignalSpec("beta_arv", "mV", 50.0)),
        initial_stim=StimState(130.0, 0.0, 0.06, True))

    def __init__(self, seed=0):
        self.seed = seed

    def _obs(self, o, t0, t1):
        return Observation(t0, t1, {"lfp": o["lfp"][0], "beta_arv": o["beta"]},
                           {s.name: s for s in self.capabilities.signals})

    def reset(self, seed=None):
        self.sim, self.t = Synthetic([self.seed if seed is None else seed]), 0.0
        self.stim = self.capabilities.initial_stim
        return self._obs(self.sim.start(), 0.0, 0.0)

    def step(self, duration_s, command):
        self.stim = self.stim.apply(command)
        o = self.sim.step(np.array([self.stim.amplitude]))
        self.t += duration_s
        return StepResult(self._obs(o, self.t - duration_s, self.t), Pulses.empty(), self.stim)


@pytest.mark.parametrize("label", cr.LABELS)
def test_one_plant_through_the_adapter_matches_the_batch(cal, label):
    def make():
        return cr.make_rules(cal, 0.7)[label]
    one = cr.run_on_plant(make(), SyntheticPlant(), 3.0, seed=10)
    many = batch({label: make}, (10,), 3.0)[label, 10]
    assert np.array_equal(one["amplitude"], many["amplitude"]) and np.array_equal(one["lfp"], many["lfp"])
