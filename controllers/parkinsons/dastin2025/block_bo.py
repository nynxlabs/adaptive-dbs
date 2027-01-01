"""Bayesian optimization in blocks of trials (Dastin-van Rijn & Widge 2025, J Neural Eng 22:036038).

Written from the paper only, in ask/tell form over a finite set of candidate settings. A zero-mean
Gaussian process with a Matern 5/2 kernel and a fixed noise SD of 1 is updated after every trial,
but its length scale and output scale are refitted only between blocks (150 trials in the paper).
It **minimizes** the measured score: the model is fitted to minus the score, so "mean" below is the
predicted benefit.

Five rules pick the next setting (Section 2.3), plus random picks for comparison:

- ``max_variance``: the largest posterior variance.
- ``ucb``: mean + sqrt(beta_t) SD, beta_t = 2 log(t^3 pi^2 / (3 p)), p = 0.01 (Eq. 13-14).
- ``gibbon``: the most information about the best value. [ours] The usual one-point form, with Gumbel
  draws of the best value.
- ``eps_greedy``: with probability 0.1 the best predicted setting, otherwise a random setting from
  the Pareto front of mean and variance.
- ``pf_gibbon``: with probability 0.3 GIBBON's pick, otherwise a random one from that front.

[ours] marks our own choices, listed in the README. The front is exact here (every undominated
candidate), where the paper uses NSGA-II.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import LinAlgError, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import log_ndtr

RULES = ("max_variance", "ucb", "gibbon", "eps_greedy", "pf_gibbon", "random")
BLOCK_TRIALS = 150            # Section 2.3
N_BLOCKS = 8                  # Section 2.3
NOISE_VAR = 1.0               # Section 2.3
UCB_P = 0.01                  # Eq. 14
EPS_GREEDY_P = 0.1            # Section 2.3
PF_GIBBON_P = 0.3             # Section 2.3

N_MAX_DRAWS = 10              # [ours] draws of the best value per GIBBON step
START_THETA = (math.log(math.log(2.0)),) * 2    # [ours] length and output scale start at ln 2
LENGTH_BOUNDS = (0.01, 10.0)  # [ours] unit-box lengths
SCALE_BOUNDS = (1e-4, 100.0)  # [ours] output variance

_LOG_2PI = math.log(2.0 * math.pi)


def distances(a, b) -> np.ndarray:
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2.0 * a @ b.T
    return np.sqrt(np.maximum(sq, 0.0))


def _matern(r, length: float) -> np.ndarray:
    t = (math.sqrt(5.0) / length) * r
    return (1.0 + t + t * t / 3.0) * np.exp(-t)


def matern52(a, b, length: float) -> np.ndarray:
    """Matern 5/2 correlation between points (rows), one length for all dimensions."""
    return _matern(distances(a, b), length)


def fit(u, y, start=START_THETA) -> tuple[float, float]:
    """Length and output variance with the highest marginal likelihood (Section 2.3). [ours] No priors.

    Repeated settings are averaged first, which changes the likelihood only by a constant.
    """
    x, idx, n = np.unique(np.asarray(u, float), axis=0, return_inverse=True, return_counts=True)
    ybar = np.bincount(idx.ravel(), weights=y) / n
    r = distances(x, x)

    def nll(th):
        k = math.exp(th[1]) * _matern(r, math.exp(th[0]))
        k[np.diag_indices_from(k)] += NOISE_VAR / n
        try:
            c = cholesky(k, lower=True, check_finite=False)
        except LinAlgError:
            return 1e10
        z = solve_triangular(c, ybar, lower=True, check_finite=False)
        return 0.5 * float(z @ z) + float(np.log(np.diag(c)).sum())

    box = [tuple(map(math.log, LENGTH_BOUNDS)), tuple(map(math.log, SCALE_BOUNDS))]
    best = minimize(nll, start, method="L-BFGS-B", bounds=box).x
    return math.exp(best[0]), math.exp(best[1])


def ucb_beta(t: int, p: float = UCB_P) -> float:
    """Eq. 14."""
    return 2.0 * math.log(t**3 * math.pi**2 / (3.0 * p))


def pareto_front(mean, var) -> np.ndarray:
    """Indices of the points no other point beats on both mean and variance."""
    order = np.lexsort((-np.asarray(mean), -np.asarray(var)))
    m = np.asarray(mean)[order]
    keep = np.r_[True, m[1:] > np.maximum.accumulate(m)[:-1]]
    return order[keep]


def draw_max(mean, sd, rng: np.random.Generator, n: int = N_MAX_DRAWS) -> np.ndarray:
    """[ours] Draws of the best value: a Gumbel law matched to the quartiles of the largest
    candidate value, with the candidates treated as independent."""
    lo = np.full(3, float(np.max(mean - 5.0 * sd)))
    hi = np.full(3, float(np.max(mean + 5.0 * sd)))
    want = np.log(-np.log([0.25, 0.5, 0.75]))
    near = mean + 5.0 * sd > lo[0]                  # the others can't be the largest
    m, s = mean[near], sd[near]
    x = 0.5 * (lo + hi)
    # Newton on log(-log P(best < x)), close to a straight line in x, kept inside a bracket
    for _ in range(60):
        z = (x[:, None] - m) / s
        log_cdf = log_ndtr(z)
        total = np.minimum(log_cdf.sum(1), -1e-300)
        miss = np.log(-total) - want                # positive: x is too low
        if np.abs(miss).max() < 1e-8:
            break
        lo, hi = np.where(miss > 0, x, lo), np.where(miss > 0, hi, x)
        slope = (np.exp(-0.5 * z * z - 0.5 * _LOG_2PI - log_cdf) / s).sum(1) / total
        with np.errstate(divide="ignore", invalid="ignore"):
            step = x - miss / slope
        x = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
    q25, q50, q75 = x
    b = (q75 - q25) / (math.log(math.log(4.0)) - math.log(math.log(4.0 / 3.0)))
    a = q50 + b * math.log(math.log(2.0))
    return a - b * np.log(-np.log(rng.uniform(1e-12, 1.0, n)))


def gibbon(mean, var, best_draws, noise_var: float = NOISE_VAR) -> np.ndarray:
    """[ours] One-point GIBBON: -1/2 of the average over draws m* of log(1 - rho^2 g (z + g)),
    z = (m* - mean) / SD, g = pdf(z) / cdf(z), rho^2 = var / (var + noise)."""
    sd = np.sqrt(var)
    z = (np.asarray(best_draws)[:, None] - mean) / sd
    g = np.exp(-0.5 * z * z - 0.5 * _LOG_2PI - log_ndtr(z))
    shrink = np.clip(g * (z + g), 0.0, 1.0)
    return -0.5 * np.log1p(-var / (var + noise_var) * shrink).mean(0)


class BlockBO:
    """``ask()`` gives the index of the next candidate, ``tell(y)`` reports its score, and
    ``end_block()`` refits the two scales.

    ``u``: candidates in the unit box, (m, d). ``start_u``, ``start_y``: the settings tried before
    the search and their scores; they needn't be candidates. ``random_pool``: indices that the
    ``random`` rule draws from (default: all).
    """

    def __init__(self, u, start_u, start_y, rule: str, rng: np.random.Generator, random_pool=None):
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        u, start_u = np.atleast_2d(np.asarray(u, float)), np.atleast_2d(np.asarray(start_u, float))
        self.rule, self._rng = rule, rng
        self._pool = np.arange(len(u)) if random_pool is None else np.asarray(random_pool)
        self.n_candidates = len(u)
        self._all = np.vstack([u, start_u])          # everything ever measured is a row of this
        self._idx = list(range(len(u), len(self._all)))
        self._y = [-float(v) for v in start_y]       # minimize: model minus the score
        if len(self._y) != len(self._idx):
            raise ValueError("start_u and start_y need the same length")
        self._t, self._pending = 0, None
        self.end_block()

    # ------------------------------------------------------------ model

    def end_block(self) -> None:
        """Refit length and output variance on every trial so far, then rebuild the posterior."""
        if self._pending is not None:
            raise RuntimeError("tell the last score before ending the block")
        self.length, self.scale = fit(self._all[self._idx], np.array(self._y))
        self._prior = self.scale * matern52(self._all, self._all, self.length)
        k = self._prior[np.ix_(self._idx, self._idx)] + NOISE_VAR * np.eye(len(self._idx))
        c = cholesky(k, lower=True, check_finite=False)
        self._n = len(self._idx)
        self._v = np.empty((self._n + BLOCK_TRIALS, len(self._all)))
        self._v[:self._n] = solve_triangular(c, self._prior[self._idx], lower=True, check_finite=False)
        self._mean = solve_triangular(c, np.array(self._y), lower=True, check_finite=False) @ self._v[:self._n]
        self._var = self.scale - (self._v[:self._n] ** 2).sum(0)

    def _update(self, j: int, y: float) -> None:
        """Add one trial at row ``j`` with the scales kept (one new row of the Cholesky solve)."""
        if self._n == len(self._v):
            self._v = np.vstack([self._v, np.empty((BLOCK_TRIALS, len(self._all)))])
        v = self._v[:self._n]
        row = self._prior[j] - v[:, j] @ v
        s = math.sqrt(max(row[j], 0.0) + NOISE_VAR)
        row /= s
        self._v[self._n] = row
        self._n += 1
        self._mean += row * ((y - self._mean[j]) / s)
        self._var -= row * row

    def predict(self) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean benefit (minus the score) and variance, without noise, per candidate."""
        m = self.n_candidates
        return self._mean[:m].copy(), np.maximum(self._var[:m], 1e-12)

    def best(self) -> int:
        """The candidate with the highest predicted benefit."""
        return int(np.argmax(self._mean[:self.n_candidates]))

    # ------------------------------------------------------------ search

    def ask(self) -> int:
        if self._pending is not None:
            raise RuntimeError("tell the last score first")
        self._t += 1
        self._pending = self._pick()
        return self._pending

    def tell(self, y: float) -> None:
        if self._pending is None:
            raise RuntimeError("ask first")
        if not math.isfinite(y):
            raise ValueError("y must be finite")
        j, self._pending = self._pending, None
        self._idx.append(j)
        self._y.append(-float(y))
        self._update(j, -float(y))

    def _pick(self) -> int:
        rule, rng = self.rule, self._rng
        if rule == "random":
            return int(rng.choice(self._pool))
        mean, var = self.predict()
        if rule == "max_variance":
            return int(np.argmax(var))
        if rule == "ucb":
            return int(np.argmax(mean + np.sqrt(ucb_beta(self._t) * var)))
        if rule == "eps_greedy" and rng.random() < EPS_GREEDY_P:
            return int(np.argmax(mean))
        if rule == "gibbon" or (rule == "pf_gibbon" and rng.random() < PF_GIBBON_P):
            return int(np.argmax(gibbon(mean, var, draw_max(mean, np.sqrt(var), rng))))
        return int(rng.choice(pareto_front(mean, var)))
