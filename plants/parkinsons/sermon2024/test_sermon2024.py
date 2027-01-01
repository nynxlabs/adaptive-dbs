"""The Sermon 2024 plant against its equations. None of these is a replication result."""
import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError
from adapters.pairing import Adapter
from controllers.parkinsons.sermon2024 import ScheduledDBS, burst_windows
from plants.parkinsons.sermon2024 import FITTED, SETS, Network, SermonPlant, pool_occupancy, pulse_steps
from plants.parkinsons.sermon2024.model import RECORDED
from plants.parkinsons.sermon2024.params import DT_S

QUIET = {"zeta": 0.0}


def _by_hand(net, stim=0.0, norm="mean"):
    """One Euler step of Eq. 1 with the double sum written out."""
    q, th = net.params, net.theta
    x = th[None, :] - th[:, None]
    f = q.f[0] + q.f[1] * np.cos(x) + q.f[2] * np.sin(x) + q.f[3] * np.cos(2 * x) + q.f[4] * np.sin(2 * x)
    total = {"mean": f.mean(axis=1), "sum": f.sum(axis=1),
             "others": (f.sum(axis=1) - np.diag(f)) / max(q.n - 1, 1)}[norm]
    k = q.k_mu * np.max(np.array(q.m) * net.pools)
    return th + (net.omega + k * total + stim * q.stim_i * np.sin(th)) * net.dt


@pytest.mark.parametrize("norm", ["mean", "others", "sum"])
@pytest.mark.parametrize("n", [2, 50])
@pytest.mark.parametrize("stim", [0.0, 0.9])
def test_a_step_is_equation_1(n, norm, stim):
    net = Network(FITTED.with_(n=n, **QUIET), 3, norm=norm)
    net.pools[:] = 0.2, 0.7, 0.6
    want = _by_hand(net, stim, norm)
    before = net.theta.copy()
    out = net.run([stim])
    assert np.allclose(np.exp(1j * net.theta), np.exp(1j * want), atol=1e-9)
    z = np.exp(1j * before)
    assert out[0, RECORDED.index("re_z")] == pytest.approx(z.mean().real)
    assert out[0, RECORDED.index("abs_z")] == pytest.approx(abs(z.mean()))
    assert out[0, RECORDED.index("abs_z2")] == pytest.approx(abs((z ** 2).mean()))
    assert out[0, RECORDED.index("coupling")] == pytest.approx(0.35)
    assert out[0, RECORDED.index("phase_rate")] == pytest.approx((want - before).mean() / (2 * np.pi * DT_S))


def test_noise_and_natural_frequency():
    # no coupling: phases drift at omega and spread by zeta sqrt(t)
    net = Network(FITTED.with_(k_mu=0.0, sigma_hz=0.0, omega_hz=10.0, n=4000), 0)
    start = net.theta.copy()
    net.run(np.zeros(100))
    d = np.angle(np.exp(1j * (net.theta - start - 2 * np.pi * 10 * 0.01)))
    assert abs(d.mean()) < 0.05
    assert d.std() == pytest.approx(5.920 * np.sqrt(0.01), rel=0.05)


def test_constant_prc():
    net = Network(FITTED.with_(k_mu=0.0, stim_i=100.0, sigma_hz=0.0, omega_hz=0.0, **QUIET), 0, prc="constant")
    start = net.theta.copy()
    net.run([1.0])
    assert np.allclose(np.angle(np.exp(1j * (net.theta - start))), 100 * DT_S / np.sqrt(2))


def test_pools_deplete_and_refill_as_equation_4():
    net = Network(FITTED, 0)
    net.run([1.0])
    assert np.allclose(net.pools, 1 - np.array(FITTED.p))
    net.run(np.zeros(10_000))               # one second of refilling, exact solution of Eq. 4
    want = 1 - np.array(FITTED.p) * np.exp(-1.0 / np.array(FITTED.tau_s))
    assert np.allclose(net.pools, want, atol=1e-4)
    weak = Network(FITTED, 0)
    weak.run([0.8])                         # Eq. 11
    assert np.allclose(weak.pools, 1 - 0.8 * np.array(FITTED.p))
    full = Network(FITTED, 0, depletion=False)
    full.run(np.ones(50))
    assert np.allclose(full.pools, 1.0)


def test_the_reserve_pool_dominates_after_long_stimulation():
    # §3.1, from Table A alone; its approach rate at 130 Hz is Eq. 7's 0.07 per second
    n = pool_occupancy(FITTED, 130.0)
    assert np.argmax(np.array(FITTED.m) * n) == 2
    assert 1 / FITTED.tau_s[2] + 130 * FITTED.p[2] == pytest.approx(0.07, abs=0.005)


def test_a_finer_step_delivers_the_same_pulse():
    kick = []
    for dt in (DT_S, DT_S / 10):
        net = Network(FITTED.with_(k_mu=0.0, stim_i=10.0, sigma_hz=0.0, omega_hz=0.0, **QUIET), 0, dt_s=dt)
        start = net.theta.copy()
        net.run([1.0, 0.0])
        kick.append(np.angle(np.exp(1j * (net.theta - start))))
        assert np.allclose(net.pools, 1 - np.array(FITTED.p), atol=1e-4)
    assert np.allclose(kick[0], kick[1], atol=1e-5)
    with pytest.raises(ValueError):
        Network(FITTED, 0, dt_s=2 * DT_S)


@pytest.mark.parametrize("hz", [3.0, 130.0, 150.0, 180.0])
def test_pulse_times(hz):
    k = np.arange(20_000)
    # Eq. 2 as printed: t mod 1/f_stim < dt. In units of 0.1 ms / f: k f mod 10000 < f
    want = np.flatnonzero((k * hz) % 10_000 < hz)
    assert np.array_equal(pulse_steps(0, len(k), hz), want)
    parts = [pulse_steps(a, 70, hz) + a for a in range(0, 19_950, 70)]
    assert np.array_equal(np.concatenate(parts), want[want < 19_950])


def test_plant_interface():
    plant = SermonPlant(seed=1)
    assert isinstance(plant, Plant)
    on = StimCommand(on=True)
    r = plant.step(0.1, on)
    assert len(r.pulses) == 13 and r.pulses.times_s[0] == 0 and r.pulses.times_s[1] == pytest.approx(0.0077)
    assert {len(v) for v in r.observation.values.values()} == {1000}
    split = SermonPlant(seed=1)
    parts = [split.step(0.01, on) for _ in range(10)]
    for name, v in r.observation.values.items():
        assert np.array_equal(v, np.concatenate([p.observation.values[name] for p in parts])), name
    plant.reset()
    assert np.array_equal(plant.step(0.1, on).observation.values["erna"], r.observation.values["erna"])
    plant.reset(2)
    assert not np.array_equal(plant.step(0.1, on).observation.values["erna"], r.observation.values["erna"])
    for bad in (StimCommand(amplitude=2.0), StimCommand(frequency_hz=200.0), StimCommand(pulse_width_ms=0.06)):
        with pytest.raises(StimCommandError):
            plant.step(0.1, bad)
    with pytest.raises(ValueError):
        plant.step(0.0005, on)
    with pytest.raises(ValueError):
        SermonPlant({"nonsense": 1})


def test_schedule_and_bursts():
    win = [(0.1, 0.5), *burst_windows(1.0, 3, 1.0, 10, 130.0, 0.005)]
    trace = Adapter(ScheduledDBS(win, 130.0, 1.0, control_period_s=0.005), SermonPlant()).run(4.0, seed=0)
    t = trace.pulses().times_s
    assert [np.sum((t >= a) & (t < a + 1)) for a in (1, 2, 3)] == [10, 10, 10]
    assert np.sum(t < 1) == 52 and t[0] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        burst_windows(0.0, 1, 1.0, 10, 130.0, 0.05)
    with pytest.raises(ValueError):
        ScheduledDBS([(0.0, 0.0125)], 130.0, control_period_s=0.005)
    with pytest.raises(ValueError):
        ScheduledDBS([(0, 2), (1, 3)], 130.0, control_period_s=0.005)


def test_table_b_and_the_slice():
    assert (SETS["low_omega"].omega_hz, SETS["low_omega"].sigma_hz, SETS["low_omega"].f[0]) == (20.0, 2.11, -0.68)
    assert SETS["low_omega_rtp"].p[2] == 0.00007 and SETS["low_omega_rtp"].tau_s[2] == 10.0
    assert SETS["slice"].n == 2 and SETS["slice"].f[0] == -0.110 and SETS["slice"].k_mu == FITTED.k_mu
