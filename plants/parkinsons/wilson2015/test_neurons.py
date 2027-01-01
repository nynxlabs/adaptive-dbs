"""Checks of the neurons' code at baseline currents the paper doesn't use. None of them is a result about the paper."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from plants.parkinsons.wilson2015 import (
    HODGKIN_HUXLEY,
    THALAMIC,
    THALAMIC_FAST_R,
    curve_from_samples,
    cycle,
    noise_curve,
    phase_of,
    population,
    pulse_samples,
    trough_shares,
)
from plants.parkinsons.wilson2015 import neurons as nn
from plants.parkinsons.wilson2015.params import pulse

CELLS = {"tc": THALAMIC.at(3.0), "tc_fast_r": THALAMIC_FAST_R.at(3.0), "hh": HODGKIN_HUXLEY.at(14.0)}


@pytest.fixture(scope="module", params=CELLS)
def cyc(request):
    return cycle(CELLS[request.param])


def test_pulses_carry_the_printed_charge():
    tc, hh = pulse(0, 110.0, 0.01), pulse(1, 23.0, 0.01)
    assert len(tc) == 60 and tc.sum() == pytest.approx(0) and tc[0] == 110 and tc[-1] == -22
    assert len(hh) == 10 and hh.sum() * 0.01 == pytest.approx(2.3)
    with pytest.raises(ValueError):
        pulse(0, 1.0, 0.03)
    u, at = nn.pulse_train(0, 110.0, 83.0, 5.0, 400.0, 0.02)
    assert np.diff(at) == pytest.approx(1000 / 83) and u.sum() == pytest.approx(0, abs=1e-9)
    assert u[u > 0].sum() * 0.02 == pytest.approx(11.0 * len(at), rel=0.03)


def test_removable_singularities():
    for V in (-40.0, -55.0):
        a, b = (nn.rhs(1, 1.0, V + d, 0.4, 0.0, 0.0) for d in (0.0, 1e-4))
        assert np.allclose(a, b, atol=0.01)


def test_cycle_is_periodic_and_step_free(cyc):
    q = cyc.neuron
    assert cyc.start[0] == pytest.approx(nn.SPIKE_MV, abs=1e-6)
    t, *y = nn._spike_time(q.kind, q.tau_r_scale, q.I_b, *cyc.start, False, np.zeros(0), 0.01, 1, 100.0)
    assert t == pytest.approx(cyc.T, abs=1e-4) and np.allclose(y, cyc.start, atol=1e-3)
    assert cycle(q, dt=0.005).T == pytest.approx(cyc.T, rel=1e-5)


def test_phase_of_a_state_on_the_cycle(cyc):
    y, ready = cyc.states(20)
    d = phase_of(cyc, y, ready) - np.arange(20) / 20
    assert np.abs(np.mod(d + 0.5, 1) - 0.5).max() < 1e-4


def test_no_pulse_no_shift_and_weak_pulses_follow_Z(cyc):
    assert np.abs(pulse_samples(cyc, 0.0, 50)).max() < 1e-4
    u, th = pulse(cyc.neuron.kind, 0.2, 0.01), np.arange(50) / 50
    within = (np.arange(len(u)) + 0.5) * 0.01 / cyc.T
    want = (noise_curve(cyc)(th[:, None] + within) * u * 0.01).sum(1)
    assert np.abs(pulse_samples(cyc, 0.2, 50, spikes=15) - want).max() < 0.03 * np.abs(want).max() + 1e-6


def test_monotone_curve_does_not_overshoot_a_step():
    x = np.arange(100) / 100
    f = curve_from_samples(x, 0.01 * (x < 0.5), monotone=True)
    v = f(np.linspace(0, 1, 5001))
    assert v.min() >= 0 and v.max() <= 0.01


def test_quiet_population_follows_the_map(cyc):
    """Without noise, a population under pulses ends where iterating f says it should."""
    S, hz = 5.0, 97.0
    x = population(cyc, S, hz, 0.0, N=6, total_ms=60.0, every=1, snapshots=3, seed=1).phases
    f = curve_from_samples(np.arange(500) / 500, pulse_samples(cyc, S, 500), monotone=True)
    for a, b in zip(x[:-1], x[1:], strict=True):
        d = b - (a + f(a) + cyc.rate_hz / hz)
        assert np.abs(np.mod(d + 0.5, 1) - 0.5).max() < 0.01


def test_noise_spreads_phases_as_Z_says(cyc):
    eps, t, N = 0.05, 40.0, 1500
    # one strength-0 pulse a few ms in gives the snapshot; everyone starts at phase 0
    x = population(cyc, 0.0, 1000.0 / t, eps, N=N, total_ms=t + 2.0, every=1, snapshots=1, seed=2, start="sync").phases[0]
    s = (np.arange(4000) + 0.5) / 4000 * t / cyc.T
    want = eps**2 * np.mean(noise_curve(cyc)(s) ** 2) * t
    d = np.mod(x - t / cyc.T + 0.5, 1) - 0.5
    assert d.var() == pytest.approx(want, rel=0.15)


def test_population_is_repeatable_and_synapses_with_zero_strength_do_nothing():
    c = cycle(CELLS["tc"])
    kw = dict(N=20, total_ms=60.0, every=1, snapshots=2)
    a, b, other = (population(c, 20.0, 97.0, 0.2, seed=s, **kw).phases for s in (3, 3, 4))
    assert np.array_equal(a, b) and not np.allclose(a, other)
    quiet = [population(c, 20.0, 97.0, 0.0, seed=3, K=k, **kw).phases for k in (0.0, 1e-12)]
    assert np.allclose(*quiet, atol=1e-6)


@pytest.mark.parametrize("K", [0.02, -0.02])
def test_synapses_follow_equation_9(K):
    """Two quiet neurons, against the equations written out again and solved by another integrator."""
    q = CELLS["tc"]
    y0 = cycle(q).states(10)[0][[2, 8]]

    def rhs(t, y):
        V, h, r, s = y.reshape(4, 2)
        d = np.array([nn.rhs(0, 1.0, V[i], h[i], r[i], q.I_b + K / 2 * s.sum() * (V[i] - 60.0)) for i in range(2)]).T
        return np.concatenate([*d, 2.0 * (1 - s) / (1 + np.exp(-(V + 37.0) / 2.0)) - 0.1 * s])

    n, dt = 2000, 0.01
    got = nn._run_coupled(0, 1.0, q.I_b, y0, np.zeros(2, bool), np.zeros(n + 1), 0.0, dt, np.array([0, n]), 1, K)[0][1]
    want, alone = (solve_ivp(f, (0, n * dt), np.append(y0.T.ravel(), [0.0, 0.0]), rtol=1e-9, atol=1e-10).y[:6, -1].reshape(3, 2).T
                   for f in (rhs, lambda t, y: np.append(np.array([nn.rhs(0, 1.0, *y[i:6:2], q.I_b) for i in range(2)]).T.ravel(), [0.0, 0.0])))
    assert np.allclose(got, want, atol=0.02) and np.abs(want - alone).max() > 0.5


def test_trough_shares_on_known_mixtures():
    r = np.random.default_rng(0)
    x = np.concatenate([r.normal(0.02, 0.04, 6000), r.normal(0.4, 0.04, 3000), r.normal(0.7, 0.04, 1000)])
    assert np.allclose(np.sort(trough_shares(x)), [0.1, 0.3, 0.6], atol=0.01)
    assert len(trough_shares(r.normal(0.99, 0.1, 5000))) == 1 and np.sum(trough_shares(x)) == pytest.approx(1)
