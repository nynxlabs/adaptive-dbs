"""Dastin-van Rijn & Widge 2025: the surfaces, the block-wise search and the runners do what the
paper's equations say. These check the code, not the paper's results."""
import math

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from adapters import dastin2025_panels as panels
from adapters.dastin2025 import (EFFECT_SIZES, SPAN, SafetyBound, candidates, draw_surface,
                                 edge_scale)
from controllers.parkinsons.dastin2025 import block_bo as bb

CFG = {"edge_reading": "sigmoid", "n_grid": 13, "n_curve": 8, "surfaces_per_effect": 1, "workers": 2,
       "start_points": [[0, 0], [150, 0], [300, 0], [300, 50], [150, 50], [0, 50]],
       "logit_clip": 0.01, "n_blocks": 2, "block_trials": 6}


def test_edge_scale_joins_zero_and_one():
    d = np.linspace(-0.1, 0.4, 501)
    for reading in ("sigmoid", "power"):
        s = edge_scale(d, reading)
        assert s[0] == 0 and s[-1] == 1 and np.all(np.diff(s) >= -1e-12)
        assert np.abs(np.diff(s)).max() < 0.02                      # a smooth rise
    assert edge_scale(0.1) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        edge_scale(0.1, "other")


def test_safety_bound_crosses_the_top_edge_and_falls():
    rng = np.random.default_rng(0)
    for _ in range(200):
        b = SafetyBound.draw(rng)
        assert b.y_us(0.0) >= 200 - 1e-9 and b.y_us(500.0) <= 200 + 1e-9    # Eq. 7's two limits
        assert np.all(np.diff(b.y_us(np.linspace(0, 500, 50))) < 0)


def test_distance_matches_a_brute_force_search():
    rng = np.random.default_rng(1)
    for _ in range(20):
        b = SafetyBound.draw(rng)
        u = rng.random((15, 2))
        x = np.linspace(-1000, 2 * b.h + 1000, 200_001)
        curve = np.column_stack([x, b.y_us(x)]) / SPAN
        near = curve[(curve[:, 1] < 4)]
        brute = np.array([np.sqrt(((near - p) ** 2).sum(1).min()) for p in u])
        d = b.distance(u)
        np.testing.assert_allclose(np.abs(d), brute, atol=2e-5)
        assert np.array_equal(d > 0, u[:, 1] * 200 < b.y_us(u[:, 0] * 500))


@pytest.mark.parametrize("es", [0.1, 0.6])
def test_surface_has_the_effect_size_as_its_depth(es):
    rng = np.random.default_rng(2)
    g = np.linspace(0, 1, 151)
    u = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    for _ in range(4):
        s = draw_surface(es, rng)
        m = s.mean(u)
        assert m.min() == pytest.approx(-es, rel=5e-3) and m.min() >= -es - 1e-9
        assert m.max() < es                                          # Section 2.2
        assert np.all(m[(u == 0).any(1) | (s.bound.distance(u) <= 0)] == 0)
        assert s.performance(np.array(s.best_u))[0] == pytest.approx(1.0)


def test_sample_noise_is_one():
    s = draw_surface(0.3, np.random.default_rng(3))
    u = np.tile(s.best_u, (20000, 1))
    y = s.sample(u, np.random.default_rng(4))
    assert y.std() == pytest.approx(1.0, abs=0.02) and y.mean() == pytest.approx(-0.3, abs=0.03)


def test_candidates_are_safe_and_flagged():
    b = SafetyBound.draw(np.random.default_rng(5))
    c = candidates(b, 21, 15)
    inner = c.u[~c.on_boundary]
    assert np.all(b.distance(inner) > 0) and inner.min() > 0 and inner.max() < 1
    assert np.abs(b.distance(c.u[-15:])).max() < 1e-4 and c.on_boundary[-15:].all()


def _direct(u, idx_u, y, length, scale):
    k = scale * bb.matern52(idx_u, idx_u, length) + np.eye(len(y))
    kq = scale * bb.matern52(u, idx_u, length)
    sol = np.linalg.solve(k, kq.T)
    return y @ sol, scale - (kq.T * sol).sum(0)


def test_updates_match_the_direct_posterior_across_blocks():
    rng = np.random.default_rng(6)
    u, start = rng.random((40, 2)), rng.random((6, 2))
    y0 = rng.normal(size=6)
    bo = bb.BlockBO(u, start, y0, "ucb", rng)
    xs, ys = list(start), list(y0)
    for _ in range(2):
        for _ in range(25):
            j = bo.ask()
            y = rng.normal() - 2 * u[j, 0]
            bo.tell(y)
            xs.append(u[j])
            ys.append(y)
        mean, var = _direct(u, np.array(xs), -np.array(ys), bo.length, bo.scale)
        np.testing.assert_allclose(bo.predict()[0], mean, atol=1e-9)
        np.testing.assert_allclose(bo.predict()[1], var, atol=1e-9)
        bo.end_block()


def test_fit_finds_the_highest_likelihood():
    rng = np.random.default_rng(7)
    u = np.repeat(rng.random((40, 2)), 3, axis=0)
    y = 3 * np.sin(5 * u[:, 0]) + rng.normal(size=len(u))
    length, scale = bb.fit(u, y)

    def ll(a, s):
        return multivariate_normal(np.zeros(len(y)), s * bb.matern52(u, u, a) + np.eye(len(y))).logpdf(y)

    here = ll(length, scale)
    assert all(here >= ll(length * a, scale * s) for a in (0.9, 1, 1.1) for s in (0.8, 1, 1.25))


def test_rules():
    assert bb.ucb_beta(1) == pytest.approx(2 * math.log(math.pi**2 / 0.03))
    mean, var = np.array([0.0, 1.0, 2.0, 1.5, 2.0]), np.array([3.0, 2.0, 1.0, 1.0, 0.5])
    assert sorted(bb.pareto_front(mean, var)) == [0, 1, 2]
    draws = bb.draw_max(np.zeros(200), np.ones(200), np.random.default_rng(8), 20000)
    true = np.random.default_rng(9).normal(size=(20000, 200)).max(1)
    np.testing.assert_allclose(np.quantile(draws, [0.25, 0.5, 0.75]),
                               np.quantile(true, [0.25, 0.5, 0.75]), atol=0.05)
    # more to learn where the prediction is high, and where it's uncertain
    a = bb.gibbon(np.array([0.0, 0.5, 0.0]), np.array([0.2, 0.2, 0.4]), [1.0, 1.2])
    assert a[1] > a[0] > 0 and a[2] > a[0]
    with pytest.raises(ValueError):
        bb.BlockBO(np.zeros((2, 2)), np.zeros((1, 2)), [0.0], "ei", np.random.default_rng(0))


class _Rng:
    """Gives the same number every time, and the middle one of any choices."""

    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value

    def uniform(self, lo, hi, n):
        return np.full(n, 0.5)

    def choice(self, options):
        return options[len(options) // 2]


def test_each_rule_picks_what_it_says():
    rng = np.random.default_rng(10)
    u, start = rng.random((60, 2)), rng.random((30, 2))
    y = -3 * np.sin(4 * start[:, 0]) + 0.1 * rng.normal(size=30)

    def pick(rule, value=0.5):
        bo = bb.BlockBO(u, start, y, rule, _Rng(value))
        return bo.ask(), *bo.predict()

    j, mean, var = pick("max_variance")
    best, from_front = int(np.argmax(mean)), _Rng(0.5).choice(bb.pareto_front(mean, var))
    assert j == np.argmax(var) != best
    assert pick("ucb")[0] == np.argmax(mean + np.sqrt(bb.ucb_beta(1) * var))
    informed = int(np.argmax(bb.gibbon(mean, var, bb.draw_max(mean, np.sqrt(var), _Rng(0.5)))))
    assert pick("gibbon")[0] == informed
    assert pick("random")[0] == 30
    assert len({best, informed, from_front}) == 3
    assert pick("eps_greedy", 0.09)[0] == best and pick("pf_gibbon", 0.29)[0] == informed
    assert pick("eps_greedy", 0.11)[0] == from_front and pick("pf_gibbon", 0.31)[0] == from_front


def test_run_all_is_reproducible_and_summarized():
    a, b = (panels.run_all(CFG, 3) for _ in range(2))
    assert a["perf"].shape == (6, len(EFFECT_SIZES), 1, 2)
    np.testing.assert_array_equal(a["perf"], b["perf"])
    assert a["perf"].max() <= 1 + 1e-6 and a["share"].min() >= 0 and a["share"].max() <= 100
    assert np.all(a["share"][-1] == 0)                               # random picks stay inside
    f = panels.summarize(a["perf"], a["share"], 0.01)
    assert f["n_regression"] == 5 * len(EFFECT_SIZES) and np.isfinite(f["best_final"])


def test_edge_variance_matches_the_direct_formula():
    x = panels.sobol(2, 16)
    ev = panels.EdgeVariance(x, "rbf", 0.4, 0.5, 7)
    for _ in range(3):
        j = np.flatnonzero(ev.edge)[np.argmax(ev.var[ev.edge])]
        x = np.vstack([x, ev.u[j]])
        ev.add_at_worst_edge()
    k = panels.correlation("rbf", x, x, 0.4) + 0.5 * np.eye(len(x))
    kq = panels.correlation("rbf", x, ev.u, 0.4)
    np.testing.assert_allclose(ev.var, 1 - (kq * np.linalg.solve(k, kq)).sum(0), atol=1e-9)
    assert ev.ratio() == pytest.approx(ev.var[ev.edge].mean() / ev.var[~ev.edge].mean())


def test_boundary_variance_entry_runs():
    out = panels.boundary_variance({"counts": [2, 4], "mid_length": 0.5, "mid_count": 4,
                                    "balance_counts": [2, 4], "noise_var": 1.0,
                                    "length_counts": [4], "n_side": 5, "balance_limit": 5}, 0)["features"]
    assert len(out["x"]) == len(set(out["x"])) == len(out["y"])
    # only a comparison that the limit hides may be missing
    missing = {k for k, v in zip(out["x"], out["y"]) if not np.isfinite(v)}
    assert all(k.startswith("balance_grows_with_") for k in missing)


def test_a_balance_the_limit_hides_is_not_counted():
    inf = math.inf
    assert panels._more(3, 5) == 1 and panels._more(5, 3) == 0 and panels._more(3, inf) == 1
    assert math.isnan(panels._more(inf, inf))
    ev = panels.EdgeVariance(panels.sobol(1, 64), "matern52", 0.5, 1.0, 21)
    n = ev.samples_to_balance(500)
    assert ev.ratio() < 1 and 0 < n < 500
    again = panels.EdgeVariance(panels.sobol(1, 64), "matern52", 0.5, 1.0, 21)
    assert math.isinf(again.samples_to_balance(int(n) - 1))
