"""Tests of the parts. Thresholds, pools and counts passed here are only test values, not any of the paper's versions."""
import numpy as np
import pytest

from plants.parkinsons.girard2021 import params as p
from plants.parkinsons.girard2021 import parts


def test_tables_cover_the_diagram():
    assert len(p.FOCUSED) == 24
    for table in (p.PROJECTING, p.BOUTONS_RANGE, p.LOCATION_RANGE):
        assert table.keys() == p.FOCUSED.keys()
    assert {k for k, v in p.BOUTONS_RANGE.items() if v is None} == {("PTN", "STN"), ("GPe", "MSN"), ("GPe", "FSI")}
    assert sum(v is None for v in p.LOCATION_RANGE.values()) == 9
    for table in (p.BOUTONS_RANGE, p.LOCATION_RANGE, p.THRESHOLD_RANGE):
        assert all(v is None or v[0] < v[1] for v in table.values())


@pytest.mark.parametrize("pair, cells", [(("MSN", "MSN"), 70), (("FSI", "FSI"), 39), (("FSI", "MSN"), 30)])
def test_source_counts_lie_within_the_ranges(pair, cells):
    """Section 2.3's three counts (rounded) lie within what Eq. 4 gives over Table 2's ranges."""
    low, high = (parts.synapses_per_target(*pair, b) / p.REDUNDANCY for b in p.BOUTONS_RANGE[pair])
    assert low - 0.5 <= cells <= high + 0.5


def test_synapse_count_uses_the_projecting_share():
    assert parts.synapses_per_target("STN", "GPe", 300) == pytest.approx(0.83 * 32 * 300 / 100)
    assert parts.synapses_per_target("CSN", "MSN", 250, input_pool=12000) == pytest.approx(12000 * 250 / 10576)
    with pytest.raises(ValueError):
        parts.synapses_per_target("CSN", "MSN", 250)
    with pytest.raises(ValueError):
        parts.synapses_per_target("STN", "GPe", 300, input_pool=32)


def test_sources_follow_the_channel_and_the_fraction():
    rng = np.random.default_rng(0)
    focused = np.concatenate([parts.draw_sources(rng, "GPe", "STN", 40.5, 1, 3, 100, False) for _ in range(400)])
    diffuse = np.concatenate([parts.draw_sources(rng, "STN", "GPe", 40.5, 1, 3, 32, False) for _ in range(400)])
    assert focused.min() >= 100 and focused.max() < 200
    assert set(diffuse // 32) == {0, 1, 2}
    counts = [len(parts.draw_sources(rng, "STN", "GPe", 40.5, 0, 3, 32, False)) for _ in range(2000)]
    assert set(counts) == {13, 14} and np.mean(counts) == pytest.approx(13.5, abs=0.05)
    with pytest.raises(ValueError):
        parts.draw_sources(rng, "GPe", "STN", 40.5, 3, 3, 100, False)


def test_a_pool_that_is_too_small_needs_repeats():
    rng, pool = np.random.default_rng(0), p.CELLS_PER_CHANNEL["MSN"]
    synapses = parts.synapses_per_target("MSN", "GPi", 250)
    assert len(parts.draw_sources(rng, "MSN", "GPi", synapses, 0, 3, pool, True)) > pool
    with pytest.raises(ValueError, match="allow repeats"):
        parts.draw_sources(rng, "MSN", "GPi", synapses, 0, 3, pool, False)


def test_attenuation():
    for nucleus in p.NUCLEI:
        g = parts.attenuation(nucleus, np.linspace(0, 1, 11))
        assert g[0] == 1.0 and np.all(np.diff(g) < 0)
    # MSN by hand: L = 0.0619 cm * sqrt(4 * 200 / (1e-4 cm * 20000)) = 0.0619 * 20 = 1.238
    assert parts.attenuation("MSN", 1.0) == pytest.approx(1 / np.cosh(1.238))


def test_neuron_matches_its_closed_form():
    dt, ms = 0.01, 2000.0
    cells = parts.Neurons("STN", 2, threshold=25.0, dt=dt)
    v_in = np.array([24.9, 40.0])
    spikes = sum(cells.step(v_in) for _ in range(round(ms / dt)))
    assert spikes[0] == 0
    assert spikes[1] * 1000 / ms == pytest.approx(parts.steady_rate("STN", 25.0, 40.0), abs=0.6)
    assert parts.steady_rate("STN", 25.0, 25.0) == 0.0
    assert parts.steady_rate("GPe", 6.0, 1e9) == pytest.approx(500.0, rel=1e-3)        # refractory limit


def test_neuron_subthreshold_decay_and_refractory_hold():
    cell = parts.Neurons("GPe", 1, threshold=10.0, dt=0.1)
    for _ in range(140):
        cell.step(5.0)
    assert cell.v[0] == pytest.approx(5 * (1 - np.exp(-1)))
    assert cell.step(1e6)[0]
    assert not any(cell.step(1e6)[0] for _ in range(20))                               # 2 ms
    assert cell.step(1e6)[0]
    with pytest.raises(ValueError):
        parts.Neurons("GPe", 1, threshold=10.0, dt=0.3)


def test_input_rates():
    assert [parts.input_rate(s, x) for s in ("CSN", "PTN") for x in (0, 1)] == [2.0, 20.0, 15.0, 46.0]
    assert parts.input_rate("CSN", 0.5) == 11.0
    for bad in (("CMPf", 0.5), ("CSN", 1.1)):
        with pytest.raises(ValueError):
            parts.input_rate(*bad)


def test_selection_measures():
    e = parts.channel_efficiency([[70.0, 0.0], [35.0, 35.0], [90.0, 80.0], [35.0, 0.0]], rest_hz=70.0)
    best, distortion = parts.selection(e)
    np.testing.assert_allclose(best, [1, 0.5, 0, 1])
    np.testing.assert_allclose(distortion, [0, 0.5, np.nan, 1 / 3])
    assert parts.totals(best, distortion) == pytest.approx((2.5, 0.5 + 1 / 3))
    assert list(parts.winner(e, margin=0.05)) == [1, -1, -1, 1]
    near = np.array([[0.50, 0.57]])
    assert parts.winner(near, 0.05)[0] == 1 and parts.winner(near, 0.1)[0] == -1
    with pytest.raises(ValueError):
        parts.channel_efficiency([1.0, 2.0], rest_hz=0.0)


def test_best_possible_totals():
    """Fig. 8's caption: 121 and 0 are the best sums over the 11 x 11 salience pairs."""
    e = np.zeros((11, 11, 2))
    e[..., 0] = 1.0
    assert parts.totals(*parts.selection(e)) == (121.0, 0.0)
