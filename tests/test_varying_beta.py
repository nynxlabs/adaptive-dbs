"""The varying-beta experiment's protocol and scores (adapters/scenarios/varying_beta.py)."""
import math

import numpy as np
import pytest

from adapters.interface import Observation
from adapters.scenarios import varying_beta as vb

N = 3000


def test_bias_arms():
    assert [(k * vb.PERIOD_S, b) for k, b in vb.bias_steps("step")] == [(0.0, 0.225), (10.0, 0.245), (30.0, 0.225)]
    assert vb.bias_steps("mid") == [(0, 0.230)]
    drift = [vb.bias_at("drift", k * vb.PERIOD_S) for k in range(N)]
    assert drift[0] == drift[2500] == drift[-1] == 0.225 and max(drift) == drift[1250] == 0.245
    assert max(abs(np.diff(drift))) < 2e-5
    with pytest.raises(ValueError):
        vb.bias_at("nope", 0.0)


@pytest.mark.parametrize("label", vb.LABELS)
def test_controllers_act_and_resume(label):
    rng, a, b = np.random.default_rng(0), vb.make_controller(label), vb.make_controller(label)
    a.reset(0)
    x = rng.uniform(0.0, 3e-4, 300)

    def act(c, v):
        return c.act(Observation(0.0, vb.PERIOD_S, {"beta_arv": np.array([v])}, {})).amplitude

    for v in x[:200]:
        act(a, v)
    b.reset(0)
    b.load_checkpoint(None, a.save_checkpoint(None))
    out = [act(a, v) for v in x[200:]]
    assert out == [act(b, v) for v in x[200:]]
    assert 0.0 <= min(out) and max(out) <= 3.0


def test_same_target_everywhere():
    assert vb.make_controller("self_tuning").target_schedule == ((0.0, vb.TARGET_UV),)
    assert vb.make_controller("dual_lif").upper_uV == vb.make_controller("onoff_lif").upper_uV == vb.TARGET_UV
    assert vb.make_controller(vb.SLOW).tau_m_s == 10.0 and vb.make_controller("dual_lif").tau_m_s == 5.0


def test_power_and_time_above():
    amp = np.full(N, 2.5)
    assert vb.power_pct(amp) == pytest.approx(100.0)
    beta = np.where(np.arange(N) % 4 == 0, 0.2, 0.05)
    assert vb.above_pct(vb.window(beta, vb.HIGH_W)) == 25.0
    with pytest.raises(ValueError):
        vb.window(beta[:2000], vb.END_W)


def test_recovery_and_turn_down():
    beta = np.full(N, 0.08)
    assert vb.recovery_s(beta, 0.104) == 0.0
    beta[500:650] = 0.3                       # over for 3 s after the rise
    r = vb.recovery_s(beta, 0.104)            # (the 1 s mean lags by most of its second)
    assert 3.0 < r <= 4.0
    beta[500:1500] = 0.3
    assert vb.recovery_s(beta, 0.104) == math.inf
    amp = np.full(N, 2.0)
    assert vb.turn_down_s(amp) == math.inf
    assert vb.first_down_s(amp) == math.inf
    amp[1500:] = 0.0
    assert vb.turn_down_s(amp) == pytest.approx(0.5, abs=0.03)
    assert vb.first_down_s(amp) == pytest.approx(1.0)        # the first whole second after the fall
    amp[1500:1750] = 2.0
    assert vb.first_down_s(amp) == pytest.approx(5.8, abs=0.03)


def test_gate():
    assert vb.at_most([1.0, 2.0, 1.5, 1.2], 10.0)["verdict"] == "pass"
    assert vb.at_most([20.0, 21.0, 22.0, 20.5], 10.0)["verdict"] == "fail"
    assert vb.at_most([5.0, 15.0, 9.0, 12.0], 10.0)["verdict"] == "undecided"


def fake_runs(seeds=range(6), dual_end=0.4):
    """Flat series: DBS off at 0.2 uV, controllers at 0.09 uV, 2 mA while beta is high."""
    rng, runs = np.random.default_rng(1), {}
    t = np.arange(N) * vb.PERIOD_S
    for s in seeds:
        noise = rng.normal(0, 0.01, N)
        for arm in ("step", "high", "low", "mid"):
            runs[arm, "off", s] = (np.zeros(N), 0.2 + noise)
            for lab, end in (("onoff_lif", 2.0), ("dual_lif", dual_end), ("self_tuning", 0.5)):
                hi = {"low": end, "mid": 1.5, "high": 2.0, "step": np.where((t >= 10) & (t < 30), 2.0, end)}[arm]
                runs[arm, lab, s] = (np.broadcast_to(hi, (N,)) + rng.normal(0, 0.01), 0.09 + noise)
    return runs


def test_score_reads_the_gates():
    out = vb.score(fake_runs())
    assert out["A"]["dual_lif"]["verdict"] == out["B"]["dual_lif"]["verdict"] == "pass"
    assert out["B"]["onoff_lif"]["verdict"] == "fail"
    assert set(out["A"]) == set(out["B"]) == {"onoff_lif", "dual_lif", "self_tuning"}  # no verdict for off
    assert out["fixed_levels"]["dual_lif"]["from"] == "this study" and out["fixed_levels"]["onoff_lif"]["B"]["verdict"] == "fail"
    assert set(out["against_self_tuning"]) == {"onoff_lif", "dual_lif"}
    assert out["against_self_tuning"]["onoff_lif"]["power"]["different"]
    assert out["cells"]["step/dual_lif"]["recovery_s"]["mean"] == 0.0
    assert vb.score(fake_runs(dual_end=2.0))["B"]["dual_lif"]["verdict"] == "fail"


def test_score_takes_missing_levels_from_saved_runs():
    full = fake_runs()
    pilot = {k: v for k, v in full.items() if k[0] == "step"}
    out = vb.score(pilot, full)
    assert out["A"] == {} and out["fixed_levels"]["dual_lif"]["from"].startswith("saved")
