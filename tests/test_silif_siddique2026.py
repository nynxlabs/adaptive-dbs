"""The SiLIF-DBS controller (Siddique et al. 2026) on its own: conductances, spikes, reset, refractory
decay, the spike-rate estimate and the amplitude map. No plant."""
import json
import math

import numpy as np
import pytest

from adapters.interface import Observation, SignalSpec
from controllers.parkinsons.siddique2026.silif import TABLE_II, SilifController, SilifNeuron

DT = 0.5e-6
PERIOD = 0.02


def obs(v=None):
    vals = np.array([] if v is None else [v], dtype=float)
    return Observation(0.0, PERIOD, {"beta_arv": vals}, {"beta_arv": SignalSpec("beta_arv", "uV", 50.0)})


def stepped(v_rf, square, currents, steps_each, dt=DT, scheme="exp"):
    """Eq. (8)-(13) step by step: the spike steps, and V, W at the end."""
    p = TABLE_II
    g7, gl = p.g_m7(v_rf, square), p.g_leak()
    decay, v, w, k, out = math.exp(-g7 * dt / p.c_rf), 0.0, 0.0, 0, []
    for i in currents:
        for _ in range(steps_each):
            k += 1
            g = gl + p.g_reset_max * (w / p.v_dd) ** p.p
            if scheme == "exp":
                v = i / g + (v - i / g) * math.exp(-g * dt / p.c_mem)
            else:
                v += dt / p.c_mem * (i - g * v)
            w *= decay
            if v >= p.v_th:
                v, w = 0.0, max(w, p.v_kick)
                out.append(k)
    return out, v, w


def test_conductances_from_table_ii():
    assert TABLE_II.g_leak() == pytest.approx(4.0e-11)
    boost = 9.0e-11 * (0.437 - 0.26) / (0.437 - 0.20)
    assert TABLE_II.g_m7(0.26) == pytest.approx(1.65e-8 * 0.102**2 + 3e-15 + boost)
    assert TABLE_II.g_m7(0.26, "rectified") == pytest.approx(3e-15 + boost)
    for v in (0.362, 0.4, 0.5):  # at and above threshold the two readings agree
        assert TABLE_II.g_m7(v) == TABLE_II.g_m7(v, "rectified")
    assert float(TABLE_II.g_rst(1.8)) == pytest.approx(2.0e-5)


@pytest.mark.parametrize("v_rf,square", [(0.26, "as_printed"), (0.26, "rectified"), (0.5, "as_printed")])
def test_jumping_matches_plain_stepping(v_rf, square):
    # changing currents, silence, and a restart
    currents = [10e-9, 0.5e-9, 0.0, 0.03e-9, 40e-9]
    n = 60_000  # 30 ms each
    spikes, v, w = stepped(v_rf, square, currents, n)
    cell, got = SilifNeuron(v_rf, m7_square=square), []
    for j, i in enumerate(currents):
        got += [j * n + s for s in cell.advance(i, n)]
    assert len(spikes) >= 4
    assert len(got) == len(spikes) and max(abs(a - b) for a, b in zip(got, spikes)) <= 1
    assert cell.v == pytest.approx(v, abs=2e-4)
    assert cell.w == pytest.approx(w, rel=1e-3)


def test_step_size_and_scheme_dont_matter():
    base = SilifNeuron(0.26).firing_rate(10e-9)
    assert SilifNeuron(0.26, dt_s=0.1e-6).firing_rate(10e-9, 0.2) == pytest.approx(base, rel=2e-3)
    euler, _, _ = stepped(0.26, "as_printed", [10e-9], 100_000, scheme="euler")
    assert 1 / (np.mean(np.diff(euler[1:])) * DT) == pytest.approx(base, rel=2e-3)


def test_reset_kick_and_refractory_decay():
    cell = SilifNeuron(0.26)
    first = cell.advance(10e-9, 200)[0]
    assert first == pytest.approx(0.5 * 1e-12 / 10e-9 / DT, rel=0.01)  # C V_TH / I with almost no leak
    cell.reset()
    cell.advance(10e-9, first)
    assert cell.v == 0.0 and cell.w == pytest.approx(1.2)
    tau_steps = round(1e-12 / cell.g_m7 / DT)
    cell.advance(0.0, tau_steps)
    assert cell.w == pytest.approx(1.2 / math.e, rel=1e-3)  # Eq. (7)


def test_the_leak_sets_the_smallest_current_that_fires():
    rheobase = TABLE_II.g_leak() * TABLE_II.v_th
    assert rheobase == pytest.approx(20e-12)
    assert SilifNeuron(0.26).advance(0.99 * rheobase, 2_000_000) == []
    assert SilifNeuron(0.26).advance(1.01 * rheobase, 2_000_000)


@pytest.mark.parametrize("kind,at_half,at_one,at_two", [
    ("error", 0, 0, 10), ("gated_ratio", 0, 0, 20), ("gated_constant", 0, 0, 10), ("ratio", 5, 10, 20)])
def test_input_maps(kind, at_half, at_one, at_two):
    c = SilifController(threshold_uV=0.1, input_map=kind)
    assert [1e9 * c.input_current(x) for x in (0.05, 0.1, 0.2)] == pytest.approx([at_half, at_one, at_two])


def test_rate_estimate_and_amplitude_map():
    c = SilifController()
    counts, amps = [], []
    for v in [0.208] * 8 + [0.05] * 6:
        amps.append(c.act(obs(v)).amplitude)
        counts.append(c.last.spikes)
        window = ([0] * 5 + counts)[-5:]
        r = 0.7 * counts[-1] / 0.02 + 0.3 * sum(window) / 0.1
        assert c.last.rate_hz == pytest.approx(r)
        assert amps[-1] == pytest.approx(3.0 * min(r / 250.0, 1.0))
    assert counts[8:] == [0] * 6                       # silent below threshold
    assert all(a > b for a, b in zip(amps[8:12], amps[9:13]))  # the window lets the amplitude fall over 100 ms
    assert amps[12] == 0.0


def test_amplitude_saturates():
    c = SilifController(v_rf=0.6)   # fast neuron: over 250 Hz
    for _ in range(6):
        a = c.act(obs(0.3)).amplitude
    assert c.last.rate_hz > 250 and a == 3.0


def test_causal_delays_by_one_call():
    xs = [0.2, 0.3, 0.05, 0.05, 0.4]
    a, b = SilifController(), SilifController(causal=True)
    ya, yb = [a.act(obs(x)).amplitude for x in xs], [b.act(obs(x)).amplitude for x in xs]
    assert yb == [0.0, *ya[:-1]]


def test_missing_samples_hold_and_none_yet_is_silent():
    c = SilifController()
    assert c.act(obs(None)).amplitude == 0.0
    c.act(obs(0.2))
    c.act(obs(None))
    assert c.last.x1_uV == 0.2


def test_checkpoint_resumes_exactly(tmp_path):
    xs = np.abs(np.random.default_rng(0).normal(0.15, 0.1, 60))
    a = SilifController()
    full = [a.act(obs(x)).amplitude for x in xs]
    b = SilifController()
    for x in xs[:30]:
        b.act(obs(x))
    saved = json.loads(json.dumps(b.save_checkpoint(tmp_path)))
    c = SilifController()
    c.load_checkpoint(tmp_path, saved)
    assert [c.act(obs(x)).amplitude for x in xs[30:]] == full[30:]
    with pytest.raises(ValueError):
        SilifController(v_rf=0.3).load_checkpoint(tmp_path, saved)


@pytest.mark.parametrize("kw", [{"input_map": "x"}, {"m7_square": "x"}, {"gain": 0}, {"alpha": 2}, {"window": 0}])
def test_bad_settings(kw):
    with pytest.raises(ValueError):
        SilifController(**kw)
