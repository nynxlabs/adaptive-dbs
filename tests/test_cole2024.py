"""SAFE-OPT (Cole et al. 2024): equations, stated rules and wiring.

The search tests run on an invented response curve. They show the code does what the paper's
algorithm says; they aren't results about SAFE-OPT.
"""
import math

import numpy as np
import pytest

from adapters.cole2024 import (FittedSubject, augment, control_amplitude, discrimination_score, final_error,
                               overshoot, samples_to_converge)
from controllers.parkinsons.cole2024.safe_opt import (GP, SAFE_BURN_IN_V, Choices, FitSetup, Hyper, HyperPrior,
                                                      NoSafeAmplitude, SafeOpt, amplitude_grid, discrimination_area,
                                                      fit_hyper, kappa, matern3, random_burn_in, run_search, safe_mask,
                                                      ucb)

GRID = amplitude_grid(5.0)
DS_FIT = FitSetup(starts=(Hyper(0.0, 2.0, 0.5, 0.2),), lower=Hyper(-1, 0.3, 0.05, 0.02), upper=Hyper(1, 10, 2, 1))
DA_FIT = FitSetup(starts=(Hyper(0.0, 2.0, 1.0, 0.3),), lower=Hyper(-3, 0.3, 0.05, 0.02), upper=Hyper(3, 10, 5, 2))
CHOICES = Choices(sd_with_noise=False, share_hyper=False)


def toy_ds(v):
    return 0.6 - 0.25 * v          # invented: safe below 2.4 V, DA highest at 1.2 V


def make(beta, eta=0.4, burn_in=SAFE_BURN_IN_V, **kw):
    return SafeOpt(GRID, eta=eta, beta=beta, burn_in_v=burn_in, choices=CHOICES, fit_ds=DS_FIT, fit_da=DA_FIT, **kw)


def test_grid_and_objective():
    assert GRID.size == 101 and GRID[1] == 0.05 and GRID[-1] == 5.0
    assert discrimination_area(0.5, 3.0) == 1.5
    assert discrimination_area(0.9, 0.0) == 0.0


def test_matern_matches_eq4():
    r = 0.7 / 2.0
    want = 1.5 ** 2 * (1 + math.sqrt(3) * r) * math.exp(-math.sqrt(3) * r)
    assert matern3([0.0], [0.7], 2.0, 1.5)[0, 0] == pytest.approx(want)
    assert matern3([1.0], [1.0], 2.0, 1.5)[0, 0] == pytest.approx(1.5 ** 2)


def test_gp_posterior_matches_the_textbook_formula():
    v, y, h = np.array([0.0, 1.0, 2.5]), np.array([0.4, 0.1, -0.3]), Hyper(0.1, 1.3, 0.7, 0.2)
    k = matern3(v, v, 1.3, 0.7) + 0.04 * np.eye(3)
    kq = matern3([1.7], v, 1.3, 0.7)
    mean, sd = GP(v, y, h).predict([1.7], False)
    assert mean[0] == pytest.approx(0.1 + (kq @ np.linalg.inv(k) @ (y - 0.1))[0])
    var = 0.49 - (kq @ np.linalg.inv(k) @ kq.T)[0, 0]
    assert sd[0] == pytest.approx(math.sqrt(var))
    assert GP(v, y, h).predict([1.7], True)[1][0] == pytest.approx(math.sqrt(var + 0.04))
    want = 0.5 * (y - 0.1) @ np.linalg.inv(k) @ (y - 0.1) + 0.5 * np.linalg.slogdet(2 * np.pi * k)[1]
    assert GP(v, y, h).neg_log_likelihood == pytest.approx(want)


def test_kappa_ucb_and_safety_rule():
    assert kappa(1) == pytest.approx(2 * math.log(math.pi ** 2 / 6))
    assert kappa(3) == pytest.approx(2 * math.log(9 * math.pi ** 2 / 6))
    assert ucb([1.0], [2.0], 0.4, 3)[0] == pytest.approx(1 + 2 * math.sqrt(0.4 * kappa(3)))
    assert ucb([1.0], [2.0], 0.0, 3)[0] == 1.0
    # strictly above zero, and a higher beta is stricter
    assert safe_mask([0.5, 0.5, 0.0], [0.4, 0.4, 0.0], 1.0).tolist() == [True, True, False]
    assert safe_mask([0.5], [0.4], 2.0).tolist() == [False]


def test_hyperprior_pulls_the_fit_and_alpha_loosens_it():
    rng = np.random.default_rng(0)
    v = np.linspace(0, 5, 12)
    y = toy_ds(v) + rng.normal(0, 0.1, v.size)
    prior = HyperPrior.from_subjects([Hyper(0.0, 0.9, 0.3, 0.2), Hyper(0.2, 1.1, 0.4, 0.3)], log_positive=True, ddof=1)
    target = prior.mean[1]

    def gap(alpha):
        return abs(math.log(fit_hyper(v, y, DS_FIT, prior, alpha).length_v) - target)

    assert gap(0.01) < 0.05 < gap(100.0)
    with pytest.raises(ValueError, match="alpha must be above 0"):
        prior.penalty(Hyper(0, 1, 1, 1), 0.0)
    with pytest.raises(ValueError, match="together"):
        fit_hyper(v, y, DS_FIT, prior, None)


def test_hyperprior_needs_subjects_that_differ():
    with pytest.raises(ValueError, match="no width"):
        HyperPrior.from_subjects([Hyper(0.0, 10, 0.3, 0.2), Hyper(0.2, 10, 0.4, 0.3)], log_positive=True, ddof=1)


def test_burn_in_order_and_safe_sampling():
    opt = make(beta=1.0)
    asked = []
    for _ in range(10):
        v = opt.ask()
        if len(opt.v) >= 3:
            # Algorithm 2 lines 5-6, recomputed: the best H_UCB among amplitudes passing Eq. 9
            mean, sd = opt.model_ds.predict(GRID, False)
            m_da, s_da = opt.model_da.predict(GRID, False)
            h = m_da + math.sqrt(0.4 * kappa(len(opt.v))) * s_da
            ok = mean - 1.0 * sd > 0
            assert ok[GRID == v].all() and h[GRID == v][0] == pytest.approx(h[ok].max())
        asked.append(v)
        opt.tell(v, toy_ds(v))
    assert asked[:3] == [0.0, 0.5, 1.0]
    # Eq. 9 trusts the fitted model, so it doesn't promise that a search never passes the true limit
    assert len(opt.estimates_v) == 7


def test_plain_search_ignores_the_safety_rule():
    # burn-in scores all unsafe: Algorithm 2 has nowhere to go, Algorithm 1 carries on
    safe, plain = make(beta=1.0), make(beta=None)
    for opt in (safe, plain):
        for v in SAFE_BURN_IN_V:
            opt.tell(v, -0.8)
    with pytest.raises(NoSafeAmplitude):
        safe.ask()
    assert plain.ask() in GRID


def test_stopping_rules():
    fixed = run_search(make(beta=1.0), toy_ds, n_max=8, stop_when_converged=False)
    assert len(fixed.v) == 8
    stopped = run_search(make(beta=1.0), toy_ds, n_max=30, stop_when_converged=True)
    assert stopped.converged and 6 <= len(stopped.v) <= 30   # three estimates need three samples past burn-in
    assert len(set(stopped.estimates_v[-3:])) == 1


def test_open_settings_have_no_defaults():
    with pytest.raises(TypeError):
        Choices()
    with pytest.raises(TypeError):
        SafeOpt(GRID, burn_in_v=SAFE_BURN_IN_V, choices=CHOICES, fit_ds=DS_FIT, fit_da=DA_FIT)
    with pytest.raises(ValueError, match="alpha"):
        make(beta=1.0, alpha=1.0)
    with pytest.raises(ValueError, match="finite"):
        make(beta=1.0).tell(0.0, float("nan"))


def test_shared_hyperparameters():
    opt = SafeOpt(GRID, eta=0.4, beta=1.0, burn_in_v=SAFE_BURN_IN_V, choices=Choices(False, True), fit_ds=DS_FIT,
                  fit_da=None)
    for v in SAFE_BURN_IN_V:
        opt.tell(v, toy_ds(v))
    assert opt.model_da.hyper == opt.model_ds.hyper


def test_random_burn_in_stays_within_five_volts():
    b = random_burn_in(np.random.default_rng(1), amplitude_grid(7.0))
    assert len(b) == 3 and all(0 <= x <= 5 for x in b)


def test_discrimination_score():
    assert discrimination_score(0, 3, 5) == 1.0
    assert discrimination_score(4, 0, 0) == -1.0
    assert discrimination_score(2, 2, 2) == 0.0
    with pytest.raises(ValueError):
        discrimination_score(0, 0, 0)


def test_subject_model_and_scores():
    v = np.tile([0.0, 1.0, 2.0, 3.0, 4.0], 4)
    ds = np.clip(toy_ds(v) + np.random.default_rng(2).normal(0, 0.05, v.size), -1, 1)
    s = FittedSubject(v, ds, GRID, DS_FIT, noise_in_samples=True)
    assert s.safety_threshold_v == pytest.approx(2.4, abs=0.2)
    assert s.best_v == pytest.approx(1.2, abs=0.2)
    assert final_error(s, s.best_v) == 0.0 and final_error(s, 4.0) > 0
    rng = np.random.default_rng(3)
    draws = [s.measure(3.0, rng) for _ in range(200)]
    assert np.mean(draws) == pytest.approx(toy_ds(3.0), abs=0.05)


def test_simulated_scores_stay_in_range():
    v = np.tile([0.0, 2.0, 4.0], 4)
    s = FittedSubject(v, np.where(v < 1, 1.0, -1.0), GRID, DS_FIT, noise_in_samples=True)
    rng = np.random.default_rng(4)
    draws = [s.measure(x, rng) for x in (0.0, 4.0) for _ in range(100)]
    assert min(draws) == -1.0 and max(draws) == 1.0


def test_augment_overshoot_convergence_and_control_point():
    v, ds = augment([1.0], [0.5])
    assert v.tolist() == [1.0, 6.0, 7.0] and ds.tolist() == [0.5, -0.3, -0.3]
    assert overshoot([0, 0.5, 1, 2.1], 1.1) == pytest.approx(1.0)
    assert samples_to_converge([3.0, 1.0, 1.1, 1.05], first_n=4) == 5
    assert samples_to_converge([1.0, 1.0], first_n=4) == 4
    assert samples_to_converge([1.2, 1.0], first_n=4) == 5   # exactly 0.2 V away doesn't count
    with pytest.raises(ValueError, match="no estimates"):
        samples_to_converge([], first_n=4)
    assert control_amplitude(0.7) == pytest.approx(1.4)
    assert control_amplitude(1.5) == 2.5
