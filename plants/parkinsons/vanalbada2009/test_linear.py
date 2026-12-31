"""The linear analysis against a solution by hand, the simulation and known limits.

Everything runs on ``OTHER``, the healthy set with every connection scaled: these tests check the code
and say nothing about how the plant compares with the paper.
"""
import numpy as np
import pytest

from plants.parkinsons.vanalbada2009 import BGTCS, healthy, linear
from plants.parkinsons.vanalbada2009.params import IDX

OTHER = healthy().with_changes(nu={k: 0.85 * v for k, v in healthy().nu.items()})


def closed_form(p, f):
    """phi_e / phi_n with the other populations eliminated by hand, loop by loop."""
    G, w = linear.gains(p), 2 * np.pi * f
    L = 1 / ((1 - 1j * w / p.alpha) * (1 - 1j * w / p.beta))

    def T(*path):                                       # T_abc.. : one L, gain and delay per link
        out = 1.0
        for a, b in zip(path, path[1:]):
            out = out * L * G[a + b] * np.exp(1j * w * p.tau[a + b])
        return out

    s, d1, d2 = 1 - T("s", "r", "s"), 1 - G["d1d1"] * L, 1 - G["d2d2"] * L
    gpe, cx = 1 - G["p2p2"] * L, 1 - G["ei"] * L
    J = 1 - T("p2", "z", "p2") / gpe
    M = (1 - T("d1", "s", "p1", "d1") / (s * d1)
         - (T("d2", "s", "p1", "z", "p2", "d2") + T("d2", "s", "p1", "p2", "d2")) / (s * d2 * gpe * J))
    loops = (T("e", "s", "e") + T("e", "s", "r", "e")) / (s * M)
    loops += T("e", "s", "p1", "d1", "e") / (s * d1 * M) + T("e", "s", "p1", "z", "e") / (s * J * M)
    loops += T("e", "s", "p1", "p2", "z", "e") / (s * gpe * J * M)
    loops += (T("e", "s", "p1", "z", "p2", "d2", "e") + T("e", "s", "p1", "p2", "d2", "e")) / (s * d2 * gpe * J * M)
    q2 = (1 - 1j * w / p.gamma_e) ** 2 - (G["ee"] * L + loops) / cx
    return L**2 * np.exp(1j * w * p.tau["es"]) * G["es"] * G["sn"] / (cx * s * M) / q2


def test_simulation_follows_the_linear_response():
    f, dt = 10.0, 1e-4
    m = BGTCS(OTHER, dt=dt, noise_sd=0.0)
    x = np.empty((20_000, 9))
    for k in range(len(x)):
        m.phi_n = OTHER.phi_n + 0.01 * np.cos(2 * np.pi * f * k * dt)
        m.step()
        x[k] = m.rates()[:, 0]
    y = x[10_000:] - x[10_000:].mean(0)                   # the second second: whole periods
    e = np.exp(2j * np.pi * f * dt * np.arange(10_001, 20_001))
    got = 2 * (e @ y) / len(y) / 0.01
    want = linear.response(OTHER, [f])[0]
    assert np.abs(got - want).max() < 0.02 * np.abs(want).max()


def test_matrix_and_closed_form_agree_with_every_projection():
    f = np.array([0.0, 1.3, 5.0, 9.0, 20.0, 46.0])
    assert closed_form(OTHER, f) == pytest.approx(linear.response(OTHER, f)[:, IDX["e"]], rel=1e-9)


def test_leaving_loops_out_is_the_same_as_cutting_a_connection_only_they_use():
    """nu_se serves two loops: e-s-e, and e-i-s-e through the inhibitory cells."""
    G, w = linear.gains(OTHER), 2 * np.pi * np.array([0.0, 4.0, 11.0])
    cut = linear.det(OTHER, G | {"se": 0.0}, w)
    assert linear.det(OTHER, G, w, (("e", "s"), ("e", "i", "s"))) == pytest.approx(cut, rel=1e-9)

    with pytest.raises(ValueError):
        linear.det(OTHER, G, w, (("e",),))


@pytest.mark.parametrize("name", ["ee", "es", "sr", "p2z", "sp1", "d2e"])
def test_a_threshold_is_where_stability_ends(name):
    G = linear.gains(OTHER)
    assert linear.unstable_roots(OTHER) == 0
    group = linear.PAIRED.get(name, (name,))
    found = {k: v for k, v in linear.thresholds(OTHER, name).items() if v}
    assert found
    for g, _ in found.values():
        at = lambda x: linear.unstable_roots(OTHER, G | {k: G[name] + x * (g - G[name]) for k in group})
        assert at(0.98) == 0 and at(1.02) > 0


def test_isolated_intrathalamic_loop_oscillates_at_the_filters_own_frequency():
    """Paper II § 5.1: without cortex and delays, f = sqrt(alpha beta) / (2 pi)."""
    p = OTHER.with_changes(nu={k: 0.0 for k in OTHER.nu if k not in ("sr", "rs", "sn")})
    p = p.with_changes(tau={k: 0.0 for k in p.tau})
    g, f = linear.thresholds(p, "rs")["upper"]
    assert f == pytest.approx(np.sqrt(p.alpha * p.beta) / (2 * np.pi), abs=1e-3)


def test_roots_solve_the_dispersion_relation():
    z = linear.roots(OTHER)
    assert len(z) and (np.diff(z.imag) <= 0).all() and (z.imag < 0).all()
    d = np.linalg.det(linear.system(OTHER, linear.gains(OTHER), 2 * np.pi * z))
    assert np.abs(d).max() < 1e-6
