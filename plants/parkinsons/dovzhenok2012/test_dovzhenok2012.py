"""Wiring and numerics of the Dovzhenok 2012 circuit. Coupled runs use made-up strengths, not the paper's, so
nothing here says how the model compares with the paper."""
import math

import numpy as np
import pytest

from adapters import Adapter, StimCommand, StimCommandError, StimLimits, StimState
from controllers.parkinsons.baselines import ContinuousDBS
from plants.parkinsons.dovzhenok2012 import (
    NORMAL,
    PARKINSONIAN,
    Circuit,
    DovzhenokPlant,
    Network,
    STNCurrent,
    Strengths,
    dopamine,
    random_start,
    relay_circuit,
    simulate,
    simulate_many,
    snr,
    spike_count,
    tremor_frequency,
    without_feedback,
    without_stn_output,
)
from plants.parkinsons.dovzhenok2012.model import N_STATE
from plants.parkinsons.dovzhenok2012.params import FEEDBACK, GPE, RELAY, STN, SYN_EXC, SYN_INH

TOY = Strengths(g_FG=0.05, g_GS=0.3, g_SF=0.2, g_FS=0.1, g_SG=0.05, g_AHP=3.0)
CIRCUIT = Circuit(TOY, V_SF=-85.0, tau_s_ms=3.0, tau_g_ms=5.0)
LIMITS = StimLimits(frequency_hz=(0.0, 200.0), amplitude=(0.0, 50.0), amplitude_units="pA/um^2",
                    pulse_width_ms=(0.0, 1.0), on_off=True)
DBS = STNCurrent(sign=1, limits=LIMITS, initial=StimState(130.0, 20.0, 0.3, on=False))


def _reference(c: Circuit, x, s_fs, s_fg, i_stn):
    """The paper's equations written out a second time, from the printed forms."""
    E = math.exp

    def up(v, th, s):
        return 1 / (1 + E(-(v - th) / s))

    def cell(p, v, n, h, r, ca, g_ahp, i_syn, stn):
        def tau(g):
            return p[f"tau0_{g}"] + p[f"tau1_{g}"] / (1 + E(-(v - p[f"theta_tau_{g}"]) / p[f"sigma_tau_{g}"]))

        def inf(g):
            return up(v, p[f"theta_{g}"], p[f"sigma_{g}"])

        if stn:
            tb, sb = p["theta_b"], p["sigma_b"]
            rr = 1 / (1 + E((r - tb) / sb)) - 1 / (1 + E(-tb / sb))
        else:
            rr = r
        i_l, i_k = p["g_L"] * (v - p["V_L"]), p["g_K"] * n**4 * (v - p["V_K"])
        i_na = p["g_Na"] * inf("m") ** 3 * h * (v - p["V_Na"])
        i_t, i_ca = p["g_T"] * inf("a") ** 3 * rr * (v - p["V_Ca"]), p["g_Ca"] * inf("s") ** 2 * (v - p["V_Ca"])
        i_ahp = g_ahp * (ca / (ca + p["k_1"])) * (v - p["V_K"])
        return [(-i_l - i_k - i_na - i_t - i_ca - i_ahp - i_syn + p["I_app"]) / p["C"],
                *(p[f"phi_{g}"] * (inf(g) - q) / tau(g) for g, q in (("n", n), ("h", h), ("r", r))),
                p["eps"] * (-i_ca - i_t - p["k_Ca"] * ca)]

    def syn(q, v, s):
        return q["alpha"] * up(v - q["theta_g"], q["theta_gH"], q["sigma_gH"]) * (1 - s) - q["beta"] * s

    g, (vs, vg, vf) = c.strengths, (x[0], x[6], x[12])
    stn = cell(c.stn, *x[0:5], g.g_AHP, g.g_GS * x[11] * (vs + 85) + g.g_FS * s_fs * (vs - 0) - i_stn, True)
    gpe = cell(c.gpe, *x[6:11], 30.0, g.g_SG * x[5] * (vg - 0) + g.g_FG * s_fg * (vg + 85), False)
    i_sf = g.g_SF * x[5] * (vf - c.V_SF)
    if c.feedback == "relay":
        p, h, r = RELAY, x[13], x[14]
        i = (p["g_L"] * (vf - p["V_L"]) + p["g_Na"] * up(vf, p["theta_m"], p["sigma_m"]) ** 3 * h * (vf - p["V_Na"])
             + p["g_K"] * (0.75 * (1 - h)) ** 4 * (vf - p["V_K"])
             + p["g_T"] * up(vf, p["theta_p"], p["sigma_p"]) ** 2 * r * (vf - p["V_T"]))
        a = p["tau1_a"] * E(-(vf - p["theta_a"]) / p["sigma_a"])
        b = p["tau1_b"] / (1 + E(-(vf - p["theta_b"]) / p["sigma_b"]))
        fb = [-i - i_sf + p["I_app"], (1 / (1 + E((vf - p["theta_h"]) / p["sigma_h"])) - h) / (1 / (a + b)),
              (1 / (1 + E((vf - p["theta_r"]) / p["sigma_r"])) - r)
              / (p["tau0_r"] + p["tau1_r"] * E(-(vf - p["theta_tau_r"]) / p["sigma_tau_r"]))]
    else:
        p = FEEDBACK
        i = (p["g_L"] * (vf - p["V_L"]) + p["g_K"] * x[13] * (vf - p["V_K"])
             + p["g_Na"] * up(vf, p["theta_m"], p["sigma_m"]) * (vf - p["V_Na"]))
        fb = [-i - i_sf + p["I_app"], (up(vf, p["theta_n"], p["sigma_n"]) - x[13]) / p["tau_n"], 0.0]
    return np.array([*stn, syn(SYN_EXC, vs, x[5]), *gpe, syn(SYN_INH, vg, x[11]), *fb,
                     syn(SYN_EXC, vf, x[15]), syn(SYN_INH, vf, x[16])])


@pytest.mark.parametrize("circuit", [CIRCUIT, relay_circuit(1.2, 1.4)], ids=["simple", "relay"])
def test_equations_match_a_second_writing(circuit):
    net, rng = Network(circuit, np.zeros(N_STATE)), np.random.default_rng(0)
    for _ in range(50):
        x = rng.uniform(0, 1, N_STATE)
        x[[0, 6, 12]] = rng.uniform(-90, 50, 3)
        s_fs, s_fg, i = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(-5, 5)
        np.testing.assert_allclose(net.derivative(x, s_fs, s_fg, i), _reference(circuit, x, s_fs, s_fg, i), rtol=1e-10)


def test_printed_values():
    assert STN["I_app"] == 32 and STN["eps"] == 3.75e-5 and GPE["g_Na"] == 120 and GPE["phi_h"] == 0.05
    d = dopamine(1.0, 1.0)
    assert d == PARKINSONIAN and dopamine(2.0, 2.0).g_GS == 0.0
    half = dopamine(1.5, 1.5)
    assert half.g_SF == 0.5 and NORMAL.g_SF == 0.25
    for name in ("g_FG", "g_GS", "g_FS", "g_AHP"):
        assert getattr(half, name) == pytest.approx(getattr(NORMAL, name))
    assert half.g_SG == pytest.approx(NORMAL.g_SG, abs=6e-4)  # printed rounded, 0.051
    s1 = dopamine(1.3, 1.0)
    assert (s1.g_FS, s1.g_SG, s1.g_AHP) == (0.43, 0.103, 8.46) and s1.g_FG == pytest.approx(0.252)


def test_lesions_and_bad_circuits():
    assert without_stn_output(CIRCUIT).strengths.g_SF == 0 and without_stn_output(CIRCUIT).strengths.g_SG == TOY.g_SG
    a = without_feedback(CIRCUIT).strengths
    assert a.g_FS == a.g_FG == 0 and a.g_SF == TOY.g_SF
    with pytest.raises(TypeError):
        Circuit(TOY)  # we didn't find V_SF, so it's never assumed silently
    with pytest.raises(ValueError):
        Circuit(TOY, V_SF=-85.0, feedback="other")
    with pytest.raises(ValueError):
        CIRCUIT.with_stn(typo=1.0)
    with pytest.raises(ValueError):
        Network(Circuit(TOY, V_SF=-85.0, tau_s_ms=0.005), np.zeros(N_STATE))


def _after(circuit, x0, t_ms, dt):
    return Network(circuit, x0, dt).advance(round(t_ms / dt), every=round(t_ms / dt))[-1]


def test_fourth_order_with_delays():
    c = Circuit(TOY, V_SF=-85.0, tau_s_ms=0.4, tau_g_ms=0.8)
    x0 = random_start(c, 3)
    x0[15], x0[16] = 0.0, 0.0
    ref = _after(c, x0, 3.2, 0.0025)
    e = [np.abs(_after(c, x0, 3.2, dt) - ref).max() for dt in (0.04, 0.02)]
    assert e[0] / e[1] > 10


def test_delays_reach_the_right_cell():
    """Nothing the feedback neuron does reaches the STN before tau_s, or the GPe before tau_g."""
    c = Circuit(Strengths(0.05, 0.0, 0.0, 0.1, 0.0, 3.0), V_SF=-85.0, tau_s_ms=3.0, tau_g_ms=5.0)
    a, b = random_start(c, 0), random_start(c, 0)
    b[12] = 0.0  # one feedback neuron starts depolarized, so it releases at once
    da = Network(c, a).advance(800)
    db = Network(c, b).advance(800)
    for i, delay in ((0, 300), (6, 500)):
        first = np.nonzero(da[:, i] != db[:, i])[0][0] + 1  # in steps of 0.01 ms
        assert delay < first <= delay + 5


def test_zero_delay_is_the_limit_of_a_short_one():
    c0, c1 = (Circuit(TOY, V_SF=-85.0, tau_s_ms=t, tau_g_ms=t) for t in (0.0, 0.01))
    x0 = random_start(c0, 1)
    np.testing.assert_allclose(_after(c0, x0, 3.0, 0.01)[:12], _after(c1, x0, 3.0, 0.01)[:12], rtol=2e-3, atol=2e-3)


def test_pieces_equal_one_run_and_threads_change_nothing():
    x0 = random_start(CIRCUIT, 2)
    whole = Network(CIRCUIT, x0).advance(4000, every=10)
    net = Network(CIRCUIT, x0)
    np.testing.assert_array_equal(np.vstack([net.advance(n, every=10) for n in (10, 990, 3000)]), whole)
    a, b = simulate_many([CIRCUIT] * 2, [x0, random_start(CIRCUIT, 5)], 40.0, workers=2)
    np.testing.assert_array_equal(a, whole[:, [0, 6, 12]])
    np.testing.assert_array_equal(b, simulate(CIRCUIT, random_start(CIRCUIT, 5), 40.0))


def test_snr_on_known_signals():
    t = np.arange(82_000) * 1e-4
    burst = -50 + 10 * np.sin(2 * np.pi * 5 / 0.82 * t)  # exactly on a bin of the 0.82 s windows, 6.098 Hz
    n_wide = np.sum((np.arange(60) / 0.82 >= 3) & (np.arange(60) / 0.82 <= 30))
    # a Hann window spreads one line's power 1/4 : 1 : 1/4 over three bins, all inside the wide band
    s = snr(burst, 0.1)
    assert s[0] == s[1] == pytest.approx(n_wide / 1.5, rel=1e-6)
    assert s[2] == pytest.approx(n_wide / 3, rel=1e-6)  # 3 bins in 4-8 Hz hold all the power
    assert tremor_frequency(burst, 0.1) == pytest.approx(5 / 0.82, abs=0.01)
    fast = snr(-50 + 10 * np.sin(2 * np.pi * 20 * t), 0.1)
    assert fast[0] < 0.05
    np.testing.assert_allclose(snr(burst, 0.1, average="spectra"), s, rtol=1e-6)
    np.testing.assert_allclose(snr(burst + 200.0, 0.1), s, rtol=1e-6)  # the mean voltage doesn't leak in
    for average in ("ratios", "spectra"):
        assert not snr(np.full(82_000, -63.21), 0.1, average=average).any()  # silence, not rounding noise
    with pytest.raises(ValueError):
        snr(burst[:100], 0.1)
    assert spike_count(np.array([-60, 10, -60, -21, -19, 0, -60.0])) == 2


# ---------------------------------------------------------------- the Plant interface


def test_plant_matches_the_network_and_resets():
    p = DovzhenokPlant(CIRCUIT, DBS, seed=4)
    obs = p.step(0.02, StimCommand()).observation
    v = simulate(CIRCUIT, random_start(CIRCUIT, 4), 20.0)
    np.testing.assert_array_equal(obs.values["stn_v"], v[:, 0])
    np.testing.assert_array_equal(obs.values["feedback_v"], v[:, 2])
    first = p.reset()
    assert len(first.values["gpe_v"]) == 0 and p.seed == 4
    np.testing.assert_array_equal(p.step(0.02, StimCommand()).observation.values["gpe_v"], v[:, 1])
    p.reset(5)
    assert not np.array_equal(p.step(0.02, StimCommand()).observation.values["stn_v"], v[:, 0])


def test_plant_refuses_what_it_should():
    p = DovzhenokPlant(CIRCUIT, DBS)
    with pytest.raises(StimCommandError):
        p.step(0.01, StimCommand(amplitude=51.0))
    with pytest.raises(ValueError):
        p.step(0.00015, StimCommand())
    with pytest.raises(TypeError):
        STNCurrent(limits=LIMITS, initial=DBS.initial)  # the sign is yours to give
    with pytest.raises(ValueError):
        STNCurrent(sign=1, limits=StimLimits(amplitude=(0, 1), amplitude_units="mA"), initial=DBS.initial)


def test_pulses_deliver_their_charge_across_step_edges():
    """Same current whether the run is cut in one piece or many, and each pulse carries amplitude x width."""
    def total(cuts):
        p, got = DovzhenokPlant(CIRCUIT, DBS, seed=1), []
        advance = p._net.advance
        p._net.advance = lambda n, every, stim: got.append(np.zeros(n) if stim is None else stim) or advance(n, every, stim)
        n_pulses = sum(len(p.step(c, StimCommand(on=True)).pulses) for c in cuts)
        return n_pulses, np.concatenate(got)

    n, one = total([0.03])
    m, many = total([0.0001] * 300)
    assert n == m == 4
    np.testing.assert_allclose(many, one, atol=1e-9)
    assert one.sum() * 0.01 == pytest.approx(4 * 20.0 * 0.3) and one.max() == pytest.approx(20.0)


def test_stimulation_moves_the_stn_the_way_its_sign_says():
    def v(sign, on):
        p = DovzhenokPlant(without_feedback(CIRCUIT), STNCurrent(sign, LIMITS, DBS.initial), seed=0)
        return p.step(0.0002, StimCommand(on=on)).observation.values["stn_v"][-1]

    assert v(-1, True) < v(-1, False) == v(1, False) < v(1, True)


def test_runs_with_a_controller():
    dbs = ContinuousDBS(130.0, amplitude=10.0, pulse_width_ms=0.3, control_period_s=0.01)
    trace = Adapter(dbs, DovzhenokPlant(CIRCUIT, DBS)).run(0.05, 0)
    assert trace is not None
