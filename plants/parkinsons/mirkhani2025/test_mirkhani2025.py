"""Checks of the Mirkhani 2025 plant against the paper's equations and printed numbers. They test our
code; none of them is a result about the model."""
from __future__ import annotations

import numpy as np
import pytest

from plants.parkinsons.mirkhani2025 import (
    FITS,
    PRINTED_CV,
    SUBJECTS,
    KuramotoNetwork,
    Params,
    asynchronous_rho,
    best_fits,
    reduced_arc,
    reduced_prc,
    reduced_rates,
)

QUIET = Params(omega0=220.0, gamma=0.0, K=0.0, sigma=0.0)


def test_printed_fits():
    assert len(FITS) == 39 and len(SUBJECTS) == 13
    for s in SUBJECTS:                      # the printed CV is the population SD / mean of "Deviation"
        d = np.array([f.deviation for f in FITS if f.subject == s])
        assert len(d) == 3
        assert d.std() / d.mean() == pytest.approx(PRINTED_CV[s], abs=1e-6)
    assert all(b.error == min(f.error for f in FITS if f.subject == b.subject) for b in best_fits())
    # omega0 in rad/s puts every rat in the high beta band; read as Hz it would not
    assert all(30 < f.omega0 / (2 * np.pi) < 40 for f in FITS)


def test_printed_deviation_is_the_distance_to_the_threshold():
    # Deviation = 2 gamma + sigma^2 - K = K_critical - K, which also settles the noise reading (D = sigma^2 / 2)
    for f in FITS:
        assert f.params().K_critical - f.K == pytest.approx(f.deviation, abs=1e-4)


def test_every_fit_is_below_the_synchronization_threshold():
    assert all(f.K < f.params().K_critical for f in FITS)
    # with sigma dt per step instead, some would synchronize
    assert any(f.K > f.params(noise="per_step_dt").K_critical for f in FITS)


def test_coupling_matches_the_pairwise_sum():
    p = QUIET.with_(K=7.0, n=12, gamma=3.0)
    net = KuramotoNetwork(p, seed=1)
    th, om = net.theta.copy(), net.omega.copy()
    pair = (p.K / p.n) * np.sin(th[0][None, :] - th[0][:, None]).sum(1)      # Eq. 1
    net.step(0.3)
    np.testing.assert_allclose(net.theta[0], th[0] + p.dt * (om[0] + pair) - 0.3 * np.sin(th[0]), atol=1e-12)


def test_noise_and_reproducibility():
    p = QUIET.with_(omega0=0.0, sigma=4.0)
    net = KuramotoNetwork([p] * 40, seed=3)
    start = net.theta.copy()
    for _ in range(200):
        net.step()
    assert (net.theta - start).var() == pytest.approx(2 * p.D * 0.1, rel=0.05)     # Eq. 2
    assert p.D == pytest.approx(8.0)
    first = net.order.copy()
    net.reset()
    for _ in range(200):
        net.step()
    np.testing.assert_array_equal(net.order, first)


def test_large_network_follows_the_reduced_model():
    """Eq. 4 and 5 against the full model with many oscillators and no noise, one pulse included."""
    p = Params(omega0=220.0, gamma=5.0, K=20.0, sigma=0.0, n=40000)
    net = KuramotoNetwork(p, seed=0)
    q = (np.arange(p.n) + 0.5) / p.n
    rng = np.random.default_rng(0)
    net.omega[0] = p.omega0 + p.gamma * np.tan(np.pi * (rng.permutation(q) - 0.5))
    # a wrapped Cauchy phase density with |r| = 0.3: the family the reduced model assumes
    net.theta[0] = 2 * np.arctan((1 - 0.3) / (1 + 0.3) * np.tan(np.pi * (q - 0.5)))
    net._measure()
    rho, psi = np.abs(net.order[0]), np.angle(net.order[0])
    assert rho == pytest.approx(0.3, abs=1e-3)
    size = 0.02
    for k in range(200):
        a = size if k == 100 else 0.0
        drho, dpsi = reduced_rates(rho, psi, omega0=p.omega0, gamma=p.gamma, K=p.K, I=a / p.dt)
        rho, psi = rho + p.dt * drho, psi + p.dt * dpsi
        net.step(a)
    assert np.abs(net.order[0]) == pytest.approx(rho, abs=0.01)
    assert np.angle(net.order[0] * np.exp(-1j * psi)) == pytest.approx(0.0, abs=0.03)


def test_reduced_model_predictions():
    psi = np.linspace(-np.pi, np.pi, 721)
    for rho in (0.05, 0.3, 0.8):
        arc, dprc = reduced_arc(rho, psi), np.gradient(reduced_prc(rho, psi), psi)
        assert np.corrcoef(arc, dprc)[0, 1] < -0.999            # the amplitude curve follows the negative slope
        assert psi[arc.argmax()] == pytest.approx(0.0) and abs(psi[arc.argmin()]) == pytest.approx(np.pi)
    size = reduced_arc(np.linspace(0, 1, 50), 0.0)
    assert (np.diff(size) < 0).all() and size[-1] == 0           # a pulse does less as synchrony grows


def test_asynchronous_level():
    net = KuramotoNetwork([QUIET] * 4000, seed=5)
    assert np.abs(net.order).mean() == pytest.approx(asynchronous_rho(200), rel=0.02)
    assert asynchronous_rho(200) == pytest.approx(0.0627, abs=1e-4)
