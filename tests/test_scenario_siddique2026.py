"""Siddique et al. 2026's comparison: copies, drive trains and scores, without a plant."""
import json

import numpy as np
import pytest

from adapters.interface import Observation
from adapters.scenarios import siddique2026 as sq


def test_measures_by_hand():
    amp = {"off": np.zeros(4), "open_loop": np.full(4, 2.5), "silif": np.array([0, 2.5, 0, 2.5])}
    beta = {"off": np.full(4, 2e-4), "open_loop": np.full(4, 5e-5), "silif": np.array([2e-4, 1e-4, 1e-4, 1e-4])}
    m = sq.measures(amp, beta)
    assert m["open_loop"]["power_uW"] == pytest.approx(24.375)
    assert m["silif"]["power_pct"] == pytest.approx(50.0)
    assert m["open_loop"]["se_printed"] == pytest.approx(25 / 24.375)
    assert m["open_loop"]["se_suppression"] == pytest.approx(75 / 24.375)
    assert m["silif"]["beta_above_pct"] == 25.0 and np.isnan(m["off"]["se_printed"])


@pytest.mark.parametrize("label", sq.LABELS)
def test_controllers_run_and_resume_from_saved_state(label):
    xs = 1e-3 * np.abs(np.random.default_rng(1).normal(0.12, 0.08, 40))

    def go(c, vals):
        return [c.act(Observation(0.0, 0.02, {"beta_arv": np.array([v])}, {})).amplitude for v in vals]
    a, b, c = (sq.make_controller(label) for _ in range(3))
    for x in (a, b, c):
        x.reset(0)
    full = go(a, xs)
    assert 0 <= min(full) and max(full) <= 3
    go(b, xs[:17])
    sq.set_controller_state(c, json.loads(json.dumps(sq.controller_state(b))))
    assert go(c, xs[17:]) == full[17:]


@pytest.mark.parametrize("label", sq.LABELS)
def test_every_row_can_be_checkpointed(label, tmp_path):
    from adapters.scenarios.fleming2020_selftuning import _checkpointable
    a, b = sq.make_controller(label), sq.make_controller(label)
    assert _checkpointable(a)            # else the runner would go on without checkpoints, silently
    a.reset(0)
    xs = 1e-3 * np.abs(np.random.default_rng(3).normal(0.12, 0.08, 30))
    feed = lambda c, vs: [c.act(Observation(0.0, 0.02, {"beta_arv": np.array([v])}, {})).amplitude for v in vs]  # noqa: E731
    feed(a, xs[:12])
    b.load_checkpoint(tmp_path, json.loads(json.dumps(a.save_checkpoint(tmp_path))))
    assert feed(b, xs[12:]) == feed(a, xs[12:])
    if label in ("onoff", "dual"):
        with pytest.raises(ValueError):
            sq.make_controller("dual" if label == "onoff" else "onoff").load_checkpoint(tmp_path, a.save_checkpoint(tmp_path))


def test_onoff_and_dual_step_by_fleming_s_ramp():
    for label, held in (("onoff", 0.24), ("dual", 0.48)):
        c = sq.make_controller(label)
        c.reset(0)
        amps = [c.act(Observation(0, .02, {"beta_arv": np.array([v * 1e-3])}, {})).amplitude for v in (.2, .2, .08, .04)]
        assert amps == pytest.approx([.24, .48, held, held - .24])


def test_panel_reads_saved_chunks(tmp_path):
    (tmp_path / "seeds0-0").mkdir()
    labels = [f"{c}/0/constant" for c in sq.LABELS]
    amp = np.array([np.full(5, 0.0 if c == "off" else 2.5) for c in sq.LABELS])
    np.savez(tmp_path / "seeds0-0" / "table.npz", labels=np.array(labels), amp=amp, beta_end=np.full(amp.shape, 1e-4))
    cfg = {"arm": "constant", "silif": "silif_v150", "run_dir": str(tmp_path)}
    got = sq.panel(cfg, 0)
    assert got["runs"]["y"] == [1.0] * 5 and got["power_pct"]["y"][1:] == [100.0] * 4
    assert sq.panel(cfg, 1)["runs"]["y"] == [0.0] * 5


def _rows(value, silif=None):
    from extras.fleming2020 import siddique2026_neuron as nc
    keys = {k for items in nc.ITEMS.values() for item in items for k in item} | set(nc.REPORTED)
    return {row: dict.fromkeys(keys, silif if row == "silif" and silif is not None else value) for row in nc.ITEMS}


def test_neuron_check_limits():
    from extras.fleming2020 import siddique2026_neuron as nc
    first = nc.allowed_multiples(("silif",), 0.05, 4)      # set 0's limits: t 5.841 and 7.453 at 3 df
    assert first["silif", "power_pct"] == pytest.approx(5.841 * 0.75**0.5, rel=1e-3)
    assert first["silif", "amp_zero_pct"] == pytest.approx(7.453 * 0.75**0.5, rel=1e-3)
    n = {k: sum(len(nc.ITEMS[r]) for r in rows) for k, (_, rows, _, _) in nc.SETS.items()}
    assert n == {"0": 5, "1": 10, "2": 17}


def test_neuron_check_rule():
    from extras.fleming2020 import siddique2026_neuron as nc
    twin = [_rows(10.0 + d) for d in (-1.0, 1.0) * 8]
    rows, sd = ("onoff", "dual"), np.std([-1.0, 1.0] * 8, ddof=1)
    limit = nc.allowed_multiples(rows, 0.05, 16)["dual", "power_pct"] * sd
    assert nc.judge([_rows(10 + 0.99 * limit)] * 2, twin, rows, 0.05)["verdict"] == "agrees"
    for bad in (10 - 1.01 * limit, float("nan")):           # one number outside, or missing, is enough
        one = _rows(10.0)
        one["dual"] = {**one["dual"], "power_pct": bad}
        assert nc.judge([one] * 2, twin, rows, 0.05)["verdict"] == "disagrees"
    tight = [_rows(10.0 + d) for d in (-1e-3, 1e-3) * 8]     # hardly any seed spread: the 5 % floor decides
    assert nc.judge([_rows(10.49)] * 2, tight, rows, 0.05)["verdict"] == "agrees"
    assert nc.judge([_rows(10.51)] * 2, tight, rows, 0.05)["verdict"] == "disagrees"


def test_near_paper_rule():
    from extras.fleming2020 import siddique2026_neuron as nc

    def at(f):
        out = _rows(1.0)
        for (row, k), p in nc.PAPER.items():
            out[row] = {**out[row], k: p * f}
        return [out] * 2
    assert nc.near_paper(at(1.1), at(1.4))["holds"]
    assert not nc.near_paper(at(1.21), at(1.4))["holds"]     # not near
    assert not nc.near_paper(at(1.1), at(1.05))["holds"]     # near, but constant drive is nearer


@pytest.mark.parametrize("label", ["onoff", "dual", "silif", "open_loop"])
def test_neuron_log_replays_through_the_controller(label, tmp_path):
    from types import SimpleNamespace

    from extras.fleming2020 import siddique2026_neuron as nc
    c = sq.make_controller(label)
    c.reset(0)
    xs = (1e-3 * np.abs(np.random.default_rng(2).normal(0.12, 0.08, 30))).tolist()
    mu = [c.act(Observation(0, .02, {"beta_arv": np.array([x])}, {})).amplitude for x in xs]
    h = tmp_path / "h.json"
    h.write_text(json.dumps([{"beta_arv": x} for x in [*xs, 0.0]]))     # the plant's record has one more: the last call's
    assert nc.replays_exactly(SimpleNamespace(steps={"mu_mA": mu}), label, h)
    assert not nc.replays_exactly(SimpleNamespace(steps={"mu_mA": [*mu[:-1], mu[-1] + 1e-9]}), label, h)


def test_set_2_needs_set_1_and_the_proofs(tmp_path):
    from extras.fleming2020 import siddique2026_neuron as nc
    (tmp_path / "proofs").mkdir()
    for p in nc.PROOFS:
        (tmp_path / "proofs" / f"{p}.ok").touch()
    with pytest.raises(SystemExit):
        nc.set2_may_run(tmp_path)                                   # no set 1 verdict
    (tmp_path / "verdict-set1.json").write_text('{"verdict": "disagrees"}')
    with pytest.raises(SystemExit):
        nc.run("off", "bursts", 0, tmp_path, None)
    (tmp_path / "verdict-set1.json").write_text('{"verdict": "agrees"}')
    nc.set2_may_run(tmp_path)
    (tmp_path / "proofs" / "resume.ok").unlink()
    with pytest.raises(SystemExit):
        nc.judge_set("2", [], "", tmp_path)
