"""F-tests in a linear mixed model with one random intercept, Satterthwaite's degrees of freedom.

For designs like `power ~ method*stim*b + (1 | patient)` (Duchet et al. 2021, Eq. 6): categorical factors, all their
interactions, and a random intercept per group. REML. Each term is tested with all the others in the model (sum-to-zero
coding, "type III"). Degrees of freedom follow Satterthwaite's method for several contrasts at once (Fai & Cornelius).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist


def _sum_coding(values: Sequence) -> np.ndarray:
    levels = sorted(set(values))
    k = len(levels)
    if k < 2:
        raise ValueError("a factor needs at least two levels")
    codes = np.vstack([np.eye(k - 1), -np.ones(k - 1)])
    return codes[[levels.index(v) for v in values]]


def _design(factors: Mapping[str, Sequence]) -> tuple[np.ndarray, dict[str, slice]]:
    coded = {name: _sum_coding(list(v)) for name, v in factors.items()}
    n = len(next(iter(coded.values())))
    blocks, terms, at = [np.ones((n, 1))], {}, 1
    for size in range(1, len(coded) + 1):
        for names in combinations(coded, size):
            block = np.ones((n, 1))
            for name in names:
                block = (block[:, :, None] * coded[name][:, None, :]).reshape(n, -1)
            terms["*".join(names)] = slice(at, at + block.shape[1])
            at += block.shape[1]
            blocks.append(block)
    return np.hstack(blocks), terms


def f_tests(y: Sequence[float], factors: Mapping[str, Sequence], groups: Sequence) -> dict[str, dict[str, float]]:
    """{term: {F, df1, df2, p}} for every factor and interaction, e.g. "method", "method*stim"."""
    y = np.asarray(y, float)
    y = (y - y.mean()) / y.std()          # F doesn't depend on the scale; the search below likes this one
    X, terms = _design(factors)
    n, p = X.shape
    if n - p < 2:
        raise ValueError("more observations than fixed effects are needed")
    if np.linalg.matrix_rank(X) < p:
        raise ValueError("some combination of levels never occurs: the interactions can't be estimated")
    names, index = np.unique(np.asarray(groups), return_inverse=True)
    sizes = np.bincount(index).astype(float)
    sums = np.zeros((len(names), p))
    np.add.at(sums, index, X)
    y_sums = np.bincount(index, y)
    XX, Xy, yy = X.T @ X, X.T @ y, float(y @ y)

    def fit(ve: float, vg: float):
        """GLS at residual variance `ve` and group variance `vg`: precision, estimate, REML log-likelihood."""
        w = vg / (ve + sizes * vg)        # V^-1 = (1 - w 11') / ve within a group
        A = (XX - (sums * w[:, None]).T @ sums) / ve
        c = (Xy - sums.T @ (w * y_sums)) / ve
        beta = np.linalg.solve(A, c)
        rss = (yy - float(w @ y_sums**2)) / ve - float(beta @ c)
        logdet = float(np.sum((sizes - 1) * np.log(ve) + np.log(ve + sizes * vg)))
        return A, beta, -0.5 * (logdet + np.linalg.slogdet(A)[1] + rss), rss

    def profile(log_ratio: float) -> tuple[float, float]:
        ratio = np.exp(log_ratio)
        ve = fit(1.0, ratio)[3] / (n - p)
        return ve, ve * ratio

    best = minimize_scalar(lambda t: -fit(*profile(t))[2], bounds=(-25.0, 15.0), method="bounded", options={"xatol": 1e-8})
    theta = np.array(profile(best.x))
    boundary = best.x < -20.0             # no group variance left: only the residual variance is uncertain
    if boundary:
        theta = np.array([fit(1.0, 0.0)[3] / (n - p), 0.0])
    free = [0] if boundary else [0, 1]
    step = 1e-4 * theta

    def at(shift: Mapping[int, float]):
        t = theta.copy()
        for k, s in shift.items():
            t[k] += s * step[k]
        return fit(*t)

    H = np.empty((len(free), len(free)))
    for a in free:
        for b in free:
            H[a, b] = (at({a: 2})[2] - 2 * at({})[2] + at({a: -2})[2]) / (4 * step[a] ** 2) if a == b else (
                at({a: 1, b: 1})[2] - at({a: 1, b: -1})[2] - at({a: -1, b: 1})[2] + at({a: -1, b: -1})[2]) / (4 * step[a] * step[b])
    spread = np.linalg.inv(-H)            # covariance of the variance estimates
    A, beta = fit(*theta)[:2]
    C = np.linalg.inv(A)
    dC = [(np.linalg.inv(at({k: 1})[0]) - np.linalg.inv(at({k: -1})[0])) / (2 * step[k]) for k in free]

    out = {}
    for name, cols in terms.items():
        values, vectors = np.linalg.eigh(C[cols, cols])
        q = len(values)
        F = float(np.sum((vectors.T @ beta[cols]) ** 2 / values) / q)
        grads = np.stack([np.einsum("ji,jk,ki->i", vectors, d[cols, cols], vectors) for d in dC], 1)
        nu = 2 * values**2 / np.einsum("ij,jk,ik->i", grads, spread, grads)
        E = float(np.sum(nu[nu > 2] / (nu[nu > 2] - 2)))
        df2 = float(nu[0]) if q == 1 else 2 * E / (E - q) if E > q else 0.0
        out[name] = {"F": F, "df1": q, "df2": df2, "p": float(f_dist.sf(F, q, df2)) if df2 > 0 else float("nan")}
    return out
