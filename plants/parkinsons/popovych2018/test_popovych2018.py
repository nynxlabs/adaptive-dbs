"""Popovych & Tass 2018: the couplings, the four-site plant and the added measures. Code checks, not results."""
from dataclasses import replace

import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError
from plants.parkinsons.popovych2018 import IRREGULAR, PERIODIC, WEAK, MultisiteConfig, MultisitePlant
from plants.parkinsons.popovych2018 import analysis as an
from plants.parkinsons.popovych2019 import Network, NetworkParams


class Constant:
    sites = 4

    def __init__(self, values):
        self.values = np.array(values, dtype=float)

    def reset(self):
        pass

    def update(self, x):
        return self.values


def test_only_the_coupling_and_the_filter_period_differ_from_2019():
    for p, g, T in ((WEAK, 1.28, 1000 / 9.91), (IRREGULAR, 1.38, 102), (PERIODIC, 1.7, 1000 / 9.06)):
        assert (p.g_gs, p.filter_period_ms) == (g, T)
        assert replace(p, g_gs=1.38, filter_period_ms=103.0) == NetworkParams()


def test_each_site_reaches_only_its_own_fifty_cells():
    a = MultisitePlant(Constant([0, 1, 0, 0]), MultisiteConfig(network=IRREGULAR), seed=0)
    b = MultisitePlant(Constant([0, 0, 0, 0]), MultisiteConfig(network=IRREGULAR), seed=0)
    assert isinstance(a, Plant)
    for p in (a, b):
        p.step(0.01, StimCommand(amplitude=5.0, on=True))
    moved = np.abs(a.net.y[0] - b.net.y[0]) > 1e-2
    assert moved[50:100].all() and not moved[:45].any() and not moved[105:].any()
    assert a.amount == [pytest.approx(5.0 / 4)] and b.amount == [0]


def test_gain_zero_or_off_is_the_bare_network():
    a, bare = MultisitePlant(Constant([1, 2, 3, 4]), seed=2), Network(seed=2)
    r = a.step(0.02, StimCommand(amplitude=5.0, on=False))
    lfp, x, _, _ = bare.advance(np.zeros(20 * 65))
    assert np.array_equal(a.net.y, bare.y) and np.array_equal(r.observation.values["stn_lfp_filtered"], x)
    assert len(x) == 260 and r.observation.t_end_s == pytest.approx(0.02)
    with pytest.raises(StimCommandError):
        a.step(0.01, StimCommand(amplitude=1e4))
    with pytest.raises(ValueError):
        a.step(0.003, StimCommand())


def _bursts(offsets, period=100.0, n=60):
    return [np.arange(n) * period + o for o in offsets]


def test_order_parameters_of_one_two_and_four_clusters():
    grid = np.arange(500.0, 5000.0, 10)
    for shift, want in ((0, (1, 1, 1)), (50, (0, 1, 1)), (25, (np.cos(np.pi / 4), 0, 1))):
        r, share = an.order_parameters(an.phases(_bursts([0] * 4 + [shift] * 4), grid))
        assert share == 1 and [r[k] for k in (1, 2, 4)] == pytest.approx(want, abs=1e-9)
    r, _ = an.order_parameters(an.phases(_bursts([0, 25, 50, 75]), grid))
    assert [r[k] for k in (1, 2, 4)] == pytest.approx((0, 0, 1), abs=1e-9)


def test_two_group_shift_finds_either_pairing():
    grid = np.arange(500.0, 5000.0, 10)
    for offs in ([0] * 4 + [26] * 4, [0, 0, 26, 26, 26, 26, 0, 0]):
        shift, within = an.two_group_shift_ms(an.phases(_bursts(offs), grid), 100.0)
        assert shift == pytest.approx(26) and within == pytest.approx(1)


def test_burst_rate_and_period_two():
    alternating = np.cumsum(np.tile([100.0, 120.0], 50))
    assert an.burst_rates_hz([alternating])[0] == pytest.approx(1000 / 110, rel=2e-3)
    assert an.period_two([alternating]) == pytest.approx(0, abs=1e-9)
    noisy = np.cumsum(100 + 10 * np.random.default_rng(0).standard_normal(5000))
    assert 0.8 < an.period_two([noisy]) < 1.2
