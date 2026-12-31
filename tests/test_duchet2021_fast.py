"""The compiled loop against the plant and controllers it stands in for, and the experiment's wiring. Seed 0, short: no results here."""
import math

import numpy as np
import pytest

from adapters import duchet2021_panels
from adapters.amplitude_fields import Focus, augmented_response, isostable_amplitude, isostable_amplitude_quick, oscillatory_power, response_field
from adapters.duchet2021_experiment import experiment, field_checks
from adapters.duchet2021_fast import LeadIn, run, trajectory
from adapters.interface import StimCommand
from controllers.essential_tremor.duchet2021.phase_space import CycleTracker, PhaseLockedPulse, PhaseSpaceStim
from plants.essential_tremor.duchet2021 import DuchetPlant, drift, fixed_point, jacobian, simulate
from plants.essential_tremor.duchet2021 import params
from plants.essential_tremor.duchet2021.similar_work import PATIENT_FITS
from plants.essential_tremor.duchet2021.toy import TOY

LEAD = LeadIn(300, 700, 1500)
DT = 0.001


def test_band_tracker():
    """Eq. 46 of the 2020 paper: from below -T to above T, dated halfway; anything inside the band is ignored."""
    t = CycleTracker(threshold=1.0)
    wave = [-2, -0.5, 0.5, -0.5, 2, 3, 0.5, -0.5, 0.5, 2, -2, 2]
    assert [t.update(x) for x in wave] == [False] * 4 + [True] + [False] * 6 + [True]
    # first crossing: samples 0 and 4, so 2; second: 10 and 11, so 10.5
    assert (t.period, t.since) == (8.5, 0.5)
    with pytest.raises(ValueError):
        CycleTracker(min_steps=3, threshold=1.0)


def test_trajectory():
    p = PATIENT_FITS[5]
    x = simulate(p, np.array([0.45, 0.87]), 400, DT, np.random.default_rng(0))
    assert trajectory(p, (0.45, 0.87), 400, DT, np.random.default_rng(0)) == pytest.approx(x, abs=1e-12)


def gamma_for(p, dE, every=1):
    x = fixed_point(p)
    focus = Focus.from_jacobian(x, jacobian(p, x))
    axes = [x[k] + np.arange(-60, 61) * 0.004 for k in range(2)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    r = isostable_amplitude_quick(lambda y: drift(p, y), grid, focus, 3, DT)
    return augmented_response(lambda y: drift(p, y), *axes, response_field(r, axes[0], dE), focus.period_s, DT, every), axes


def slow(p, make, steps, in_update):
    """The same run from the pieces: lead-in, tracker statistics, then the plant and the controller step by step."""
    rng = np.random.default_rng(0)
    lead = simulate(p, fixed_point(p), LEAD.start, DT, rng)
    stats = lead[LEAD.ramp:LEAD.ramp + LEAD.stats, 0]
    c = make(float(stats.mean()), 0.2 * float(stats.std()))
    for E in lead[LEAD.ramp + LEAD.stats:LEAD.start, 0]:
        c.cycle.update(E - c.centre)
    plant = DuchetPlant(p, 0, max_amplitude=1.0, start=lead[-1], pulse_in_update=in_update)
    plant._rng = rng
    x, E, kicks = lead[-1], [], []
    for _ in range(steps):
        on = c.decide(*(x if isinstance(c, PhaseSpaceStim) else x[:1]))
        E.append(x[0])
        kicks.append(on)
        obs = plant.step(DT, StimCommand(on=on, amplitude=c.amplitude)).observation
        x = np.array([obs.latest("E"), obs.latest("I")])
    return np.array(E), np.array(kicks), c


@pytest.mark.parametrize("p,dE", [(TOY, 0.01), (PATIENT_FITS[1], 0.008), (PATIENT_FITS[5], 0.003), (PATIENT_FITS[6], 0.008)])
@pytest.mark.parametrize("in_update", [True, False])
def test_same_pulses_and_signal_as_the_controllers(p, dE, in_update):
    steps = 6000
    gamma, axes = gamma_for(p, dE)
    cases = [({"field": (gamma, *axes), "b": b}, lambda c, T, b=b: PhaseSpaceStim(gamma, *axes, amplitude=dE, b=b, centre=c, dt_s=DT, threshold=T))
             for b in (-5.0, 0.1, 10.0)]
    cases += [({"phase_rad": a}, lambda c, T, a=a: PhaseLockedPulse(a, amplitude=dE, centre=c, dt_s=DT, threshold=T))
              for a in (0.0, math.pi / 2, 11 * math.pi / 6)]
    for how, make in cases:
        E, kicks, c = slow(p, make, steps, in_update)
        signal, fast_kicks = np.empty(steps), np.zeros(steps, bool)
        r = run(p, fixed_point(p), DT, LEAD, steps, np.random.default_rng(0), threshold_sd=0.2, amplitude=dE, pulse_in_update=in_update,
                signal=signal, kicks=fast_kicks, **how)
        assert np.array_equal(kicks, fast_kicks) and kicks.sum() == r.pulses > 5
        assert signal == pytest.approx(E, abs=1e-9)
        assert (r.centre, r.threshold) == pytest.approx((c.centre, c.cycle.threshold))
        assert r.power == pytest.approx(oscillatory_power(E, DT), rel=1e-9) == pytest.approx(E.var(), rel=1e-6)


def test_coarser_lookahead_keeps_the_same_values():
    p, dE = PATIENT_FITS[1], 0.008
    fine, _ = gamma_for(p, dE)
    coarse, _ = gamma_for(p, dE, 10)
    assert np.array_equal(coarse, fine[..., ::10])


def test_b_zero_is_refused():
    gamma, axes = gamma_for(TOY, 0.01)
    with pytest.raises(ValueError):
        run(TOY, (0.5, 0.5), DT, LEAD, 10, np.random.default_rng(0), threshold_sd=0.2, field=(gamma, *axes), b=0.0)


CONFIG = {"b": [-5, 5], "patients": [5], "magnitudes": [0, 2], "dt_s": DT, "hilbert_dt_s": DT, "lookahead_dt_s": DT, "trial_s": 5.0, "trials": 2,
          "field_seed": 0, "phase_seeds": [0], "region_periods": 20, "rtol": 1e-6, "atol": 1e-9, "threads": 2}


@pytest.mark.parametrize("n", [1, 5, 6])
def test_rescaled_isostable_amplitude_settles(n):
    """At the paper's n, on a few points: our r no longer moves with n or with the tolerances. Our unscaled form's r is mostly solver error for patient 5 at these tolerances."""
    p = PATIENT_FITS[n]
    x = fixed_point(p)
    focus = Focus.from_jacobian(x, jacobian(p, x))
    points = x + np.array([[0.02, 0.0], [-0.01, 0.01], [0.0, -0.02], [0.01, 0.015]])
    periods = {1: 80, 5: 60, 6: 120}[n]
    r, earlier, loose = (isostable_amplitude(lambda y: drift(p, y), points, focus, m, rtol=t, atol=1e-3 * t, rescaled=True)
                         for m, t in ((periods, 1e-10), (periods - 10, 1e-10), (periods, 1e-9)))
    assert earlier == pytest.approx(r, rel=0.01) and loose == pytest.approx(r, rel=1e-3)


def test_rescaling_changes_nothing_where_the_plain_form_is_accurate():
    p = PATIENT_FITS[1]
    x = fixed_point(p)
    focus = Focus.from_jacobian(x, jacobian(p, x))
    points = x + np.array([[0.05, 0.0], [-0.02, 0.03]])
    a, b = (isostable_amplitude(lambda y: drift(p, y), points, focus, 5, rtol=1e-11, atol=1e-14, rescaled=k) for k in (False, True))
    assert a == pytest.approx(b, rel=1e-6)


def test_field_checks_wiring(monkeypatch):
    monkeypatch.setitem(params.FULL_PERIODS, 5, 3)
    out = field_checks(CONFIG | {"thin": 9, "back": 1, "steps_s": [0.001]}, 0)
    f = dict(zip(out["features"]["x"], out["features"]["y"]))
    assert f["max_jacobian_error"] < 5e-4 and f["tolerance_p5"] < f["settled_p5"]


def test_full_part_wiring(monkeypatch):
    monkeypatch.setitem(params.FULL_HILBERT, "simulations", 4)
    monkeypatch.setitem(params.FULL_HILBERT, "periods", 30)
    monkeypatch.setitem(params.FULL_PERIODS, 5, 3)
    out = experiment(CONFIG | {"part": "full", "magnitudes": [2], "b": [5]}, 0)
    assert len(out["share"]["x"]) == 3


def test_experiment_wiring(tmp_path):
    """Two short trials of one patient: labels, counts and the cache. The numbers mean nothing."""
    config = CONFIG | {"part": "quick", "cache_dir": str(tmp_path)}
    out = experiment(config, 0)
    f = dict(zip(out["features"]["x"], out["features"]["y"]))
    assert len(out["share"]["x"]) == 12 and f["cases"] == 4 and f["unstimulated_runs"] == 2
    files = sorted(tmp_path.iterdir())
    assert len(files) == 1 + 3 * 2
    assert experiment(config, 0) == out and sorted(tmp_path.iterdir()) == files
    locked = experiment(CONFIG | {"part": "locked", "b": [-5], "magnitudes": [2]}, 0)
    f = dict(zip(locked["features"]["x"], locked["features"]["y"]))
    assert f["named_cases"] == 1 and f["best_phase_deg p5 x1"] % 30 == 0


@pytest.mark.parametrize("n", [1, 5, 6])
def test_thread_count_changes_nothing(monkeypatch, n):
    """Bit for bit, fields included, through the panel's entry point and its PAWTRACE_THREADS."""
    config = CONFIG | {"part": "quick", "patients": [n], "magnitudes": [1], "b": [5], "dt_s": 1e-4, "hilbert_dt_s": 1e-4, "trials": 3, "threads": 1}
    monkeypatch.setitem(params.QUICK_ISOSTABLE, n, (3, params.QUICK_ISOSTABLE[n][1]))
    monkeypatch.setitem(params.QUICK_HILBERT, n, (40, 20))   # more than the 32 parts, so some hold two
    monkeypatch.delenv("PAWTRACE_THREADS", raising=False)
    one = duchet2021_panels.experiment(config, 0)
    for threads in ("3", "8"):
        monkeypatch.setenv("PAWTRACE_THREADS", threads)
        assert duchet2021_panels.experiment(config, 0) == one
