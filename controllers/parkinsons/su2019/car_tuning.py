"""How Su et al. 2019 chose their PI gains: a linear model of the plant, then a stability test.

1. Fit a controlled auto-regressive (CAR) model from stimulation frequency u to beta power y with
   recursive least squares (Eq. 1-4), and pick its order with Akaike's criterion (Eq. 5-6).
2. Put the model in a loop with the incremental PI controller and check the closed loop with the
   Routh-Hurwitz conditions (Eq. 9-14).

The loop's `error` can be taken either way round: D = 1 - G for "beta_minus_reference", which is what
`FrequencyPI` uses, and D = 1 + G for "reference_minus_beta". The data are fitted as given, not centered.

We didn't find the fitted coefficients as numbers (Fig. 3B plots them), or how (0.80, 0.05) was picked among the
stable gains. So we use the printed gains, and haven't worked them out again ourselves.

Source: Front Neurosci 13:956 (CC BY 4.0), written from the paper only. licenses.yaml: `controller.su2019`.
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np


def regressors(y, u, n_a: int, n_b: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows phi(k) = [-y(k-1) .. -y(k-n_a), u(k) .. u(k-n_b)] and their y(k) (Eq. 2)."""
    y, u = np.asarray(y, dtype=float), np.asarray(u, dtype=float)
    if y.shape != u.shape or y.ndim != 1:
        raise ValueError("y and u must be 1-D and equally long")
    k = np.arange(max(n_a, n_b), len(y))
    cols = [-y[k - i] for i in range(1, n_a + 1)] + [u[k - i] for i in range(n_b + 1)]
    return np.stack(cols, axis=1), y[k]


def fit_rls(y, u, n_a: int, n_b: int, *, p0: float) -> tuple[np.ndarray, np.ndarray]:
    """Recursive least squares (Eq. 4) from theta = 0, P = p0 * I. Returns (a, b).

    We didn't find the start values. The larger p0, the closer to plain least squares.
    """
    phi, target = regressors(y, u, n_a, n_b)
    theta, P = np.zeros(phi.shape[1]), p0 * np.eye(phi.shape[1])
    for x, t in zip(phi, target):
        Px = P @ x
        K = Px / (1.0 + x @ Px)
        theta = theta + K * (t - x @ theta)
        P = P - np.outer(K, Px)
    return theta[:n_a], theta[n_a:]


def predict_one_step(y, u, a, b) -> np.ndarray:
    """Eq. (3): each value from the measured past. Starts at sample max(n_a, n_b)."""
    phi, _ = regressors(y, u, len(a), len(b) - 1)
    return phi @ np.concatenate([a, b])


def predict_free_run(y, u, a, b) -> np.ndarray:
    """Eq. (7): each value from the model's own past, started from the first measured samples."""
    u, m = np.asarray(u, dtype=float), max(len(a), len(b) - 1)
    out = list(np.asarray(y, dtype=float)[:m])
    for k in range(m, len(u)):
        out.append(-sum(a[i] * out[k - 1 - i] for i in range(len(a)))
                   + sum(b[i] * u[k - i] for i in range(len(b))))
    return np.array(out[m:])


def rmse(y, y_e) -> float:
    """Eq. (5)."""
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(y_e)) ** 2)))


def aic(e_rmse: float, n: int, n_a: int, n_b: int) -> float:
    """Eq. (6), with K = n_a + n_b + 1.

    Compare orders on the same samples only (`best_order`): the score depends on N.
    """
    K = n_a + n_b + 1
    L = -n / 2 * math.log(2 * math.pi) - n / 2 * math.log(e_rmse ** 2 / n) - n / 2
    return (2 * K - 2 * L) / n + 2 * K * (K + 1) / (n - K - 1)


def best_order(y, u, max_order: int, *, p0: float) -> tuple[int, int]:
    """The (n_a, n_b) in 1..max_order with the lowest AIC, all fitted and scored on the same outputs:
    those from sample max_order on, the first with a full past for every order."""
    scores = {}
    for na in range(1, max_order + 1):
        for nb in range(1, max_order + 1):
            m = max(na, nb)
            ys, us = y[max_order - m:], u[max_order - m:]
            a, b = fit_rls(ys, us, na, nb, p0=p0)
            scores[na, nb] = aic(rmse(ys[m:], predict_one_step(ys, us, a, b)), len(ys) - m, na, nb)
    return min(scores, key=scores.get)


def characteristic(a, b, kp: float, ki: float,
                   error: Literal["beta_minus_reference", "reference_minus_beta"]) -> np.ndarray:
    """(m4, m3, m2, m1, m0) of Eq. (11) for a third-order model: a = (a1..a3), b = (b0..b3)."""
    if len(a) != 3 or len(b) != 4:
        raise ValueError("Eq. (9)-(14) are for n_a = n_b = 3")
    s = {"reference_minus_beta": 1.0, "beta_minus_reference": -1.0}[error]
    a1, a2, a3 = a
    b0, b1, b2, b3 = (s * v for v in b)
    k = kp + ki
    return np.array([1 + b0 * k, a1 - 1 + b1 * k - b0 * kp, a2 - a1 + b2 * k - b1 * kp,
                     a3 - a2 + b3 * k - b2 * kp, -a3 - b3 * kp])


def routh_coefficients(m) -> np.ndarray:
    """(n4, n3, n2, n1, n0) of Eq. (13), from z = (w + 1) / (w - 1)."""
    m4, m3, m2, m1, m0 = m
    return np.array([m0 + m1 + m2 + m3 + m4, -4 * m0 - 2 * m1 + 2 * m3 + 4 * m4,
                     6 * m0 - 2 * m2 + 6 * m4, -4 * m0 + 2 * m1 - 2 * m3 + 4 * m4,
                     m0 - m1 + m2 - m3 + m4])


def routh_stable(a, b, kp: float, ki: float,
                 error: Literal["beta_minus_reference", "reference_minus_beta"]) -> bool:
    """Eq. (14)."""
    n4, n3, n2, n1, n0 = n = routh_coefficients(characteristic(a, b, kp, ki, error))
    return bool(np.all(n > 0) and n3 * n2 > n4 * n1 and n3 * n2 * n1 > n4 * n1 ** 2 + n3 ** 2 * n0)
