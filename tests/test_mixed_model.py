"""Mixed-model F-tests against the textbook analysis of variance, which a balanced design has to reproduce."""
import numpy as np
import pytest
from scipy.stats import f as f_dist

from adapters.mixed_model import f_tests


def balanced(effect, group_sd=3.0, reps=4, seed=0):
    rng = np.random.default_rng(seed)
    g, a, b, _ = (v.ravel() for v in np.meshgrid(range(3), range(3), range(4), range(reps), indexing="ij"))
    y = 5.0 + rng.normal(0, group_sd, 3)[g] + effect * (a == 1) + 0.3 * b + rng.normal(0, 1, len(g))
    return y, a, b, g


@pytest.mark.parametrize("effect", [0.0, 0.8])
def test_balanced_design_matches_the_analysis_of_variance(effect):
    y, a, b, g = balanced(effect)
    out = f_tests(y, {"a": a, "b": b}, g)
    cells = np.array([[y[(a == i) & (b == j)].mean() for j in range(4)] for i in range(3)])
    # patients are additive here: residual = total - patients - cells
    resid = y - cells[a, b] - np.array([y[g == k].mean() for k in range(3)])[g] + y.mean()
    df2 = len(y) - 12 - 2
    mse = np.sum(resid**2) / df2
    n = len(y) / 12
    ss = {"a": 4 * n * np.sum((cells.mean(1) - y.mean()) ** 2) / 2, "b": 3 * n * np.sum((cells.mean(0) - y.mean()) ** 2) / 3,
          "a*b": n * np.sum((cells - cells.mean(1)[:, None] - cells.mean(0) + y.mean()) ** 2) / 6}
    for term, ms in ss.items():
        assert out[term]["F"] == pytest.approx(ms / mse, rel=1e-5)
        assert out[term]["df2"] == pytest.approx(df2, rel=2e-3)
        assert out[term]["p"] == pytest.approx(f_dist.sf(ms / mse, out[term]["df1"], df2), rel=0.02)


def test_scale_doesnt_matter_and_no_group_effect_is_fine():
    y, a, b, g = balanced(0.5, group_sd=0.0, seed=3)
    small = f_tests(1e-5 * y + 2.0, {"a": a, "b": b}, g)
    assert small["a"]["F"] == pytest.approx(f_tests(y, {"a": a, "b": b}, g)["a"]["F"], rel=1e-4) and 0 < small["a"]["p"] < 1


def test_levels_that_differ_between_groups():
    """The paper's design: one patient is stimulated at other magnitudes than the two others."""
    y, a, b, g = balanced(0.0, seed=5)
    out = f_tests(y, {"a": a, "b": np.where(g == 1, b + 2, b)}, g)
    assert out["a"]["df1"] == 2 and out["b"]["df1"] == 5 and out["a"]["df2"] == pytest.approx(len(y) - 18 - 2, abs=1.0)
    with pytest.raises(ValueError):
        f_tests(y, {"a": a, "b": np.where(a == 1, b + 9, b)}, g)


def test_false_positive_rate():
    """300 data sets without an effect: about 5% come out below 0.05."""
    hits = 0
    for s in range(300):
        y, a, b, g = balanced(0.0, reps=1, seed=100 + s)
        hits += f_tests(y, {"a": a, "b": b}, g)["a"]["p"] < 0.05
    assert 5 <= hits <= 28
