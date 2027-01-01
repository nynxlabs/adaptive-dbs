"""Wiring checks: the code against the paper's equations and tables. None of them checks a result of the paper."""
import math
from dataclasses import replace

import numpy as np
import pytest

from adapters.interface import Plant, StimCommand, StimCommandError, StimLimits, StimState
from plants.parkinsons.leblois2006 import DBSDrive, LebloisPlant, Network, Readings, detailed, movement_input, reduced, striatal_input
from plants.parkinsons.leblois2006 import analysis as an
from plants.parkinsons.leblois2006 import params as p
from plants.parkinsons.leblois2006.model import CTX, GPI, STN, STR, TH

# Made-up weights, well inside the stable range.
MILD = replace(reduced(0.3), g={"gpi_str": 2.0, "th_gpi": 0.3, "ctx_th": 0.9, "stn_ctx": 1.0, "gpi_stn": 1.0, "str_ctx": 0.3})


def test_table1_loop_sums():
    q = reduced(0.5)
    assert q.g_plus == pytest.approx(0.97 * 0.3 * 12 * 0.5)
    assert q.g_minus == pytest.approx(0.97 * 0.3 * 3.4 * 2)
    d = p.DELAYS
    assert d["ctx_th"] + d["th_gpi"] + d["gpi_str"] + d["str_ctx"] == 26  # stated with Fig. 4
    assert d["ctx_th"] + d["th_gpi"] + d["gpi_stn"] + d["stn_ctx"] == 20


def test_dopamine_equations():
    assert p.striatal_threshold(100) == pytest.approx(-0.02)
    assert p.striatal_threshold(0) == pytest.approx(-0.02 + 0.03 * (1 - 1.1 / (1 + 0.1 * math.e**3)))
    assert p.corticostriatal(60) == pytest.approx(0.375)
    with pytest.raises(ValueError):
        detailed(120)
    with pytest.raises(ValueError):
        Readings(noise="other")


def test_eq12_check_size():
    assert round(1 / (1 / 500 + 1 / p.N_SIM)) == p.K_GPI_STR_CHECK


def test_settles_on_the_linear_state():
    lo, hi = an.linear_window(MILD)
    h = lo + 0.5 * (min(hi, lo + 1) - lo)
    want = an.linear_state(MILD, h)
    assert (want > 0).all()
    got = Network(MILD).advance(6000, ctx=h).full[-1]
    assert got == pytest.approx(np.repeat(want[:, None], 2, axis=1), abs=1e-9)


def test_symmetric_state_matches_eqs_26_to_28():
    h, g, t = 0.2, MILD.g, MILD.threshold
    i0 = g["ctx_th"] * (g["th_gpi"] * (t["gpi"] + 1.4 * g["gpi_stn"] * t["stn"] - g["gpi_str"] * t["str"]) - t["th"])  # Eq. 31
    ctx = (h + i0 - t["ctx"]) / (1 - MILD.g_plus + 1.4 * MILD.g_minus)
    assert an.linear_state(MILD, h)[:3] == pytest.approx([ctx, g["str_ctx"] * ctx - t["str"], g["stn_ctx"] * ctx - t["stn"]])


@pytest.mark.parametrize("lam", [0.0, 0.03 + 0.05j, -0.02 + 0.11j])
def test_eq14_is_the_determinant(lam):
    q, tau = reduced(0.5), p.TAU
    m = np.eye(10, dtype=complex)  # activities of both circuits; each link filters by its own time constant and delay
    link = lambda name, mu=1.0: q.g[name] * np.exp(-lam * q.delays[name]) / (1 + lam * tau * mu)  # noqa: E731
    for k in (0, 5):
        other = 5 - k
        m[k + CTX, k + TH] -= link("ctx_th")
        m[k + STR, k + CTX] -= link("str_ctx")
        m[k + STN, k + CTX] -= link("stn_ctx", q.mu)
        m[k + GPI, k + STN] -= link("gpi_stn")
        m[k + GPI, other + STN] -= q.gamma * link("gpi_stn")
        m[k + GPI, k + STR] += link("gpi_str")
        m[k + TH, k + GPI] += link("th_gpi")
    scale = ((1 + lam * tau * q.mu) * (1 + lam * tau) ** 4) ** 2
    assert np.linalg.det(m) * scale == pytest.approx(an.loop_gain(q, lam) * an.loop_gain(q, lam, symmetric=False))


def test_onset_frequency_solves_eq14():
    d = {"str_ctx": 6.0, "gpi_str": 1.0, "th_gpi": 2.0, "ctx_th": 3.0, "stn_ctx": 6.0, "gpi_stn": 1.0}
    nu = 2 * math.pi * an.onset_frequency(12.0, p.TAU) / 1000
    need = (1 + (p.TAU * nu) ** 2) ** 2  # what Eq. 14 asks of (1 + gamma) G- minus G+
    q = replace(MILD, delays=d, mu=1.0)
    q = replace(q, g=q.g | {"gpi_stn": (need + q.g_plus) / (1.4 * q.g["ctx_th"] * q.g["th_gpi"] * q.g["stn_ctx"])})
    assert abs(an.loop_gain(q, 1j * nu)) < 1e-9


def test_delays_and_time_constants():
    """A cortical step reaches the STN after its delay and one Euler step, then rises with the slow time constant."""
    q = replace(MILD, threshold=dict.fromkeys(p.POPULATIONS, 0.0), g=MILD.g | {"ctx_th": 0.0, "th_gpi": 0.0})
    run = Network(q).advance(200, ctx=1.0).full[:, :, 0]
    first = round(p.DELAYS["stn_ctx"] / p.DT) + 1
    assert run[first - 1, STN] == 0 and run[first, STN] == pytest.approx(p.DT / (p.TAU * p.MU))
    first = round(p.DELAYS["str_ctx"] / p.DT) + 1
    assert run[first - 1, STR] == 0 and run[first, STR] == pytest.approx(0.3 * p.DT / p.TAU)


def test_cross_connection_and_signs():
    q = replace(MILD, threshold=dict.fromkeys(p.POPULATIONS, 0.0) | {"gpi": -1.0, "th": -5.0}, g=MILD.g | {"ctx_th": 0.0, "str_ctx": 0.0})
    end = Network(q).advance(4000, stn=np.tile([1.0, 0.0], (4000, 1))).full[-1]
    assert end[GPI] == pytest.approx([2.0, 1.4])  # own circuit G, the other one 0.4 G
    assert end[TH] == pytest.approx([5 - 0.3 * 2.0, 5 - 0.3 * 1.4])


def test_random_wiring_has_the_printed_counts():
    net = Network(detailed(100), 5)
    for name, k in p.K_SIM.items():
        for w in net.links[name]:
            row = np.asarray((w != 0).sum(axis=1)).ravel()
            assert row.mean() == pytest.approx(k, rel=0.02)
            assert abs(w).max() == pytest.approx(net.params.g[name] / k)
    assert abs(net.cross[0]).max() == pytest.approx(0.4 * 12.5 / 446)
    assert (net.links["gpi_str"][0] != net.links["gpi_str"][1]).sum() > 0
    assert net.threshold[STR].mean() == pytest.approx(-0.02, abs=0.001) and net.threshold[STR].std() == pytest.approx(0.01, rel=0.05)


@pytest.mark.parametrize("noise, dt, sd", [("per_step", 0.5, 0.05), ("per_step", 0.25, 0.05), ("density", 0.5, 0.05 * 2**0.5), ("density", 0.25, 0.1)])
def test_noise_size(noise, dt, sd):
    q = replace(detailed(100, Readings(noise=noise), n=200), g=dict.fromkeys(p.PROJECTIONS, 0.0), threshold=dict.fromkeys(p.POPULATIONS, -9.0))
    run = Network(q, 1, dt=dt).advance(400)
    assert run.full[:, TH].std() * 200**0.5 == pytest.approx(sd, rel=0.1)


def test_seeds_repeat():
    a, b, c = (Network(detailed(50, n=60), s).advance(50).full for s in (3, 3, 4))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_advance_in_pieces_is_the_same_run():
    whole, net = Network(detailed(50, n=60), 3).advance(60).full, Network(detailed(50, n=60), 3)
    assert np.array_equal(whole, np.concatenate([net.advance(25).full, net.advance(35).full]))


def test_inputs():
    h = movement_input(3000, 500.0, 0.15)
    t = np.arange(3000) * p.DT
    assert h.max() == pytest.approx(0.15) and t[h.argmax()] == 750  # Fig. 8 caption: t_m = 750 ms
    assert h[t <= 500].max() == 0 and h[t >= 1000].max() == 0
    s = striatal_input(3000, 500.0, 0.001)
    assert (s[:, 0] == -s[:, 1]).all() and t[s[:, 0] > 0].min() == 500.5 and t[s[:, 0] > 0].max() == 699.5


def test_rhythm_measure():
    t = np.arange(20000) * 0.5
    hz, size = an.rhythm(3 + 0.7 * np.sin(2 * np.pi * 11 * t / 1000), 0.5)
    assert hz == pytest.approx(11, abs=0.13) and size == pytest.approx(0.7, rel=0.02)


LIMITS = StimLimits(frequency_hz=(0, 200), amplitude=(0, 5), amplitude_units="a.u.", pulse_width_ms=(0, 1), on_off=True)


def test_plant_interface():
    drive = DBSDrive(-1.0, LIMITS, StimState(130.0, 0.0, 0.1, True))
    plant = LebloisPlant(MILD, drive, 1)
    assert isinstance(plant, Plant)
    off = plant.step(1.0, StimCommand())
    on = plant.step(1.0, StimCommand(amplitude=3.0))
    assert len(off.observation.values["stn1_rate"]) == 1000 and len(on.pulses) == 130
    assert on.observation.latest("stn1_rate") < off.observation.latest("stn1_rate")
    with pytest.raises(StimCommandError):
        plant.step(0.01, StimCommand(amplitude=9.0))
    with pytest.raises(ValueError):
        plant.step(0.0005, StimCommand())
    plant.reset()
    again = plant.step(1.0, StimCommand())
    assert np.array_equal(again.observation.values["gpi2_rate"], off.observation.values["gpi2_rate"])
