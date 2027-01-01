"""Chen et al. 2026: PI and fuzzy adaptive PI, circuit settings, scores and panel guard.

Made-up inputs and the mock plant only. Nothing here runs the paper's circuit."""
import numpy as np
import pytest

from adapters import chen2026_panels as P
from adapters.interface import Observation, SignalNeed, SignalSpec
from adapters.scenarios import chen2026 as S
from controllers.parkinsons.chen2026 import fuzzy_pi as F

NEED = SignalNeed("b", "a.u.")
KW = {"output_sign": -1, "update_period_s": 0.1, "beta_scale": 1.0}


def obs(t, beta):
    return Observation(t - 0.1, t, {"b": np.array([beta])}, {"b": SignalSpec("b", "a.u.", 10.0)})


def gains(defuzzify="centroid", kp_factor=1.0, ki_factor=1.0):
    return F.FuzzyGains(F.MembershipSets.even(3.0), F.MembershipSets.even(1.0), 3.0, 3.0,
                        kp_factor, ki_factor, defuzzify)


# ---- PI

@pytest.mark.parametrize("sign", (1, -1))
def test_pi_law(sign):
    c = F.IncrementalPI(NEED, 110.0, f0_hz=50.0, **{**KW, "output_sign": sign, "beta_scale": 2.0})
    assert c.act(obs(0.0, 60.0)).frequency_hz == 50.0       # the first frequency holds for one period
    e0, e1 = 110 - 120.0, 110 - 130.0
    want = 50.0 + sign * (0.8 * (e1 - e0) + 0.05 * e1)
    assert c.act(obs(0.1, 65.0)).frequency_hz == pytest.approx(want)


def test_pi_starts_late_and_stays_in_range():
    c = F.IncrementalPI(NEED, 110.0, start_s=2.0, **KW)
    assert c.act(obs(1.9, 500.0)).on is False
    first = c.act(obs(2.0, 500.0))
    assert first.on and first.frequency_hz == 5.0
    freqs = [c.act(obs(2.0 + 0.1 * k, 500.0 + 100 * k)).frequency_hz for k in range(1, 30)]
    assert max(freqs) == 150.0
    freqs = [c.act(obs(5.0 + 0.1 * k, 0.0)).frequency_hz for k in range(200)]
    assert min(freqs) == 5.0


def test_a_moving_target_enters_the_error_at_its_own_time():
    c = F.IncrementalPI(NEED, S.step_target, f0_hz=50.0, **KW)
    c.act(obs(9.9, 100.0))
    assert c.act(obs(10.0, 100.0)).frequency_hz == pytest.approx(50.0 - (0.8 * 40 + 0.05 * 50))


def test_open_choices_are_required():
    with pytest.raises(TypeError):
        F.IncrementalPI(NEED, 110.0)
    with pytest.raises(ValueError):
        F.IncrementalPI(NEED, 110.0, **{**KW, "output_sign": 0})
    with pytest.raises(TypeError):
        F.FuzzyAdaptivePI(NEED, 110.0, **KW)


# ---- fuzzy system

def test_rule_table_against_a_second_transcription():
    # typed again from Table 2, by column (E = NB ... PB), each from EC = NB down to PB
    kp = ("PB PB PM PM PS Z Z", "PB PB PM PS PS Z NS", "PM PM PM PS Z NS NS", "PM PS PS Z NS NM NM",
          "PS PS Z NS NS NM NM", "PS Z NS NM NM NM NB", "Z Z NS NS NS NB NB")
    ki = ("NB NB NM NM NS Z Z", "NB NB NM NS NS Z Z", "NB NM NS NS Z PS PM", "NM NM NS Z PS PM PM",
          "NM NS Z PS PS PM PB", "Z Z PS PS PM PB PB", "Z Z PS PM PM PB PB")
    for table, columns in ((F.RULES_KP, kp), (F.RULES_KI, ki)):
        assert [[F.SETS[k] for k in col] for col in table.T] == [c.split() for c in columns]


def test_even_sets_cover_the_range_and_hold_inputs_inside():
    m = F.MembershipSets.even(3.0)
    g = m.grades(np.linspace(-3, 3, 601))
    assert g.min() >= 0 and g.max() <= 1 and g.max(axis=0).min() >= 0.5 - 1e-9
    assert np.allclose(m.grades(np.arange(-3, 4)), np.eye(7))
    assert np.allclose(m.grades(9.0), m.grades(3.0))


def test_outputs_at_set_peaks_are_the_tables_sets():
    f = gains("mom")
    for i in range(7):
        for j in range(7):
            kp, ki = f(j - 3.0, i - 3.0)
            assert kp == pytest.approx((F.RULES_KP[i, j] - 3) / 3, abs=6e-3)
            assert ki == pytest.approx((F.RULES_KI[i, j] - 3) / 3, abs=6e-3)
    kp, ki = gains()(0.0, 0.0)
    assert abs(kp) < 1e-9 and abs(ki) < 1e-9


def test_max_min_inference_by_hand():
    # E halfway between Z and PS, EC at Z: dkp rules Z and NS both fire at 1/2
    u = np.linspace(-1, 1, 401)
    tri = lambda c: np.clip(1 - np.abs(u - c) * 3, 0, None)
    shape = np.maximum(np.minimum(0.5, tri(0.0)), np.minimum(0.5, tri(-1 / 3)))
    assert gains()(0.5, 0.0)[0] == pytest.approx((u * shape).sum() / shape.sum(), abs=1e-6)


def test_output_factors_scale_the_changes():
    a, b = gains()(1.3, -0.4), gains(kp_factor=1.0, ki_factor=0.1)(1.3, -0.4)
    assert b == pytest.approx((a[0], 0.1 * a[1]))


def test_fapi_gains_stay_in_range_and_follow_the_chosen_update():
    for update, fsign in (("initial", 1), ("initial", -1), ("previous", 1)):
        c = F.FuzzyAdaptivePI(NEED, 110.0, fuzzy=F.FuzzyGains(
            F.MembershipSets.even(3.0), F.MembershipSets.even(1.0), 135.0, 1350.0, 1.0, 0.1, "centroid"),
            gain_update=update, fuzzy_sign=fsign, **KW)
        c.act(obs(0.0, 150.0))
        for k in range(1, 40):
            c.act(obs(0.1 * k, 150.0))
            assert 0.3 <= c.kp <= 1.0 and 0.01 <= c.ki <= 0.1
        dkp, dki = c.fuzzy(fsign * -40.0, 0.0)
        if update == "initial":
            assert c.kp == pytest.approx(np.clip(0.8 + dkp, 0.3, 1.0))
            assert c.ki == pytest.approx(np.clip(0.05 + dki, 0.01, 0.1))
        else:
            assert (c.kp, c.ki) == (1.0, 0.01)     # small changes add up to the limits
    c.reset(0)
    assert (c.kp, c.ki, c.u) == (0.8, 0.05, 5.0)


# ---- circuit settings and scores

def test_conductances_follow_the_printed_lines():
    assert S.conductances(0.0) == pytest.approx({"gm": 2.6, "gcostr_direct": 0.07, "ggege": 0.0125})
    assert S.conductances(1.0) == pytest.approx({"gm": 1.7, "gcostr_direct": 0.026, "ggege": 0.05})
    with pytest.raises(ValueError):
        S.conductances(1.1)


def test_circuit_is_the_plant_with_those_settings_and_the_13_35_band():
    c = S.ChenCircuit({"pd": 0.5, "conductances": "chen2026", "threads": 1}, 3)      # built, never reset or stepped
    assert c.config["overrides"] == S.conductances(0.5) and c.config["threads"] == 1
    assert [s.name for s in c.capabilities.signals] == [S.SIGNAL]
    assert S.ChenCircuit({"pd": 1, "conductances": "kumaravelu2016"}).config == {"state": "pd"}
    for bad in ({"pd": 0.5, "conductances": "kumaravelu2016"}, {"pd": 1, "conductances": "x"},
                {"pd": 1, "conductances": "chen2026", "state": "pd"}):
        with pytest.raises(ValueError):
            S.ChenCircuit(bad)


def test_beta_is_the_power_from_13_to_35_hz(monkeypatch):
    f = np.arange(0, 101.0)
    monkeypatch.setattr(S, "population_spectrum", lambda *a: (f, np.ones((1, f.size))))
    c = S.ChenCircuit({"pd": 1, "conductances": "chen2026"})
    c._net, c._gpi, c._n = type("Clock", (), {"t_ms": 1000.0}), None, 10      # no network
    assert c._power() == pytest.approx(22.0)
    seen = c._observe(0, [c._power()])
    assert seen.latest(S.SIGNAL) == pytest.approx(22.0) and seen.t_end_s == pytest.approx(1.0)


def test_step_target():
    assert [S.step_target(t) for t in (0, 9.9, 10, 14.9, 15, 20, 25, 30)] == [110, 110, 150, 150, 120, 160, 130, 130]


def test_scores():
    t = np.arange(1, 301) / 10
    beta = np.where(t <= 2, 999.0, 121.0)
    assert S.mean_beta(t, beta) == pytest.approx(121.0)
    assert S.relative_error(t, beta, lambda s: 110.0) == pytest.approx(0.1)
    assert S.mean_frequency(2 + np.arange(28 * 130) / 130) == pytest.approx(130.0)


# ---- panels

CONFIG = {
    "circuit": {"factory": "adapters.scenarios.chen2026:ChenCircuit", "signal": S.SIGNAL,
                "settings": {"pd": 1.0, "conductances": "chen2026"}},
    "cleared": None, "output_sign": -1, "update_period_s": 0.1, "pulse": {}, "runs": 1, "calibration_seeds": [90],
    "fuzzy": {"inputs": {"limit": 3.0, "even": True}, "outputs": {"limit": 1.0, "even": True},
              "error_range": 135.0, "rate_range": 1350.0, "kp_factor": 1.0, "ki_factor": 0.1,
              "defuzzify": "centroid", "gain_update": "initial", "fuzzy_sign": 1},
}


DATED = "a person, 2027-01-01, made up"


@pytest.mark.parametrize("entry", (P.chen_constant, P.chen_steps))
@pytest.mark.parametrize("cleared", (None, {}, {"circuit": DATED}, {"circuit": DATED, "output_sign": DATED},
                                     dict.fromkeys(P.TO_SETTLE, "pending"), {**dict.fromkeys(P.TO_SETTLE, DATED),
                                                                             "circuit": None}))
def test_panels_refuse_until_every_setting_has_a_dated_note(entry, cleared, monkeypatch):
    monkeypatch.setattr(S.ChenCircuit, "__init__", lambda *a: pytest.fail("the circuit was built"))
    with pytest.raises(RuntimeError, match="waits for open settings"):
        entry({**CONFIG, "cleared": cleared}, 0)


def test_panel_wiring_on_the_mock_plant():
    mock = {"factory": P.MOCK, "signal": "beta_power", "settings": {"beta_off": 3.0}}
    out = P.chen_constant({**CONFIG, "circuit": mock}, 0)["features"]
    d = dict(zip(out["x"], out["y"]))
    assert d["ol130.hz"] == pytest.approx(130.0, abs=0.1)
    assert 5.0 <= d["pi.hz"] <= 150.0 and 5.0 <= d["fapi.hz"] <= 150.0
    out = P.chen_steps({**CONFIG, "circuit": mock}, 0)["features"]
    steps = dict(zip(out["x"], out["y"]))
    assert {"pi.error", "fapi.error"} <= set(steps) and not any(k.startswith("ol130") for k in steps)
    assert steps["pi.error"] != d["pi.error"]
    with pytest.raises(ValueError, match="calibration seeds"):
        P.chen_constant({**CONFIG, "circuit": mock}, 90)
    with pytest.raises(ValueError, match="empty"):
        P.chen_constant({**CONFIG, "circuit": mock, "calibration_seeds": []}, 0)
