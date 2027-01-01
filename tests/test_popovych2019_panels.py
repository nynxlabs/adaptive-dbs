"""Popovych & Tass 2019, the panel runner: the run cache, the summaries and the choice of wave-free
networks. Checks of our code, not results."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from adapters import popovych2019_panels as pp


def test_panel_runner_caches_and_summarises(tmp_path, monkeypatch):
    monkeypatch.setenv("POPOVYCH_CACHE", str(tmp_path))
    calls = []

    def fake(task):
        calls.append(task)
        K = task["condition"]["K"]
        return {"R": 1 - K / 4, "Ton": 0.5, "amount": K / 2, "period_ms": 103.0, "x_max": 0.0, "stn_rate_hz": 1.0,
                "phase_coverage": 1.0, "wave_share": 0.0, "burst_lengths_s": [1.0, 6.0]}

    monkeypatch.setattr(pp, "simulate", fake)
    cfg = {"t_stim_s": 20, "spinup_s": 0.0, "t_from_s": 50, "t_end_s": 60, "min_silence_ms": 30, "ramp_at": "start", "networks": 2,
           "ramps": 3, "levels": [0.625], "sweeps": [{"name": "c", "signal": "constant", "K": [0, 1, 2]}]}
    out = pp.efficiency(cfg, 5)
    f = dict(zip(out["features"]["x"], out["features"]["y"]))
    assert f["c.amount_at_0.625"] == pytest.approx(0.75)
    assert len(calls) == 2 + 6 + 6 and {t["network_seed"] for t in calls} == {5, 6}
    assert {t["ramp_ms"] for t in calls if t["condition"]["K"]} == {0.0, 1000.0, 2000.0}
    pp.efficiency(cfg, 5)
    assert len(calls) == 14                            # everything came from the cache
    assert all(json.loads(p.read_text())["result"]["Ton"] == 0.5 for p in tmp_path.glob("*.json"))


def test_network_selection_takes_the_first_wave_free_ones_in_order(tmp_path, monkeypatch):
    monkeypatch.setenv("POPOVYCH_CACHE", str(tmp_path))
    monkeypatch.setenv("RL_DBS_WORKERS", "4")
    monkeypatch.setattr(pp, "ProcessPoolExecutor", ThreadPoolExecutor)
    good = {312, 315, 316, 317}
    monkeypatch.setattr(pp, "_candidate", lambda t: (t["network_seed"] in good, [0]))
    out = tmp_path / "nets.json"
    assert pp.select_networks(out, 311, 24, 3, 300.0, 30.0)
    d = json.loads(out.read_text())
    assert d["chosen"] == [312, 315, 316] and d["judged"] == 6 and d["rejected"] == 3
    with pytest.raises(SystemExit):
        pp.select_networks(out, 311, 24, 3, 300.0, 30.0)               # chosen once
    assert not pp.select_networks(tmp_path / "few.json", 311, 5, 3, 300.0, 30.0)
    assert json.loads((tmp_path / "few.json").read_text())["judged"] == 5

    monkeypatch.setattr(pp, "LISTS", tmp_path)
    cfg = {"networks_file": "nets.json", "networks": 3, "ramps": 1, "spinup_s": 300.0, "min_silence_ms": 30.0}
    assert [t["network_seed"] for t in pp.tasks_for(cfg, 311, {"K": 1.0})] == [312, 315, 316]
    for bad in ({**cfg, "networks_file": "few.json"}, {**cfg, "spinup_s": 600.0}):
        with pytest.raises(ValueError):
            pp.network_seeds(bad, 311)


def test_wave_free_rule_wants_no_turn_at_every_second():
    def spun(turns_before, turns_after):                    # a wave that ends 30 s before zero
        t, c = [], []
        for j in range(200):
            for a, b, w in ((-70e3, -30e3, turns_before), (-30e3, 0.0, turns_after)):
                s = np.arange(a, b, 100.0) + (100 * w * j / 200) % 100
                t.append(s)
                c.append(np.full(len(s), j))
        return {"t": np.concatenate(t), "c": np.concatenate(c)}

    assert pp.wave_free(spun(0, 0), 200, 30.0)[0]
    assert not pp.wave_free(spun(2, 2), 200, 30.0)[0] and not pp.wave_free(spun(1, 0), 200, 30.0)[0]


def test_network_selection_command_with_real_workers(tmp_path, monkeypatch):
    # one second of spin-up can't fill the rule's last minute, so every candidate is rejected
    monkeypatch.setenv("POPOVYCH_CACHE", str(tmp_path))
    monkeypatch.setenv("RL_DBS_WORKERS", "2")
    out = tmp_path / "nets.json"
    monkeypatch.setattr(sys, "argv", ["select", str(out), "--first", "0", "--tries", "2", "--need", "1",
                                      "--spinup-s", "1", "--min-silence-ms", "30", "--network", '{"g_gs": 1.34}'])
    with pytest.raises(SystemExit) as e:
        pp.main()
    d = json.loads(out.read_text())
    assert e.value.code == 3 and not d["complete"] and d["rejected"] == 2 and d["chosen"] == []
    assert d["network"] == {"g_gs": 1.34}
    assert len(list(tmp_path.glob("*.npz"))) == 2 and set(d["candidates"]["0"]["turns"]) == {None}


def test_the_published_list_follows_its_rule():
    d = json.loads((pp.LISTS / "wave-free-networks.json").read_text())
    assert d["rule"] == pp.RULE
    judged = {int(s): c for s, c in d["candidates"].items() if c["judged"]}
    assert list(judged) == list(range(311, 323)) and len(judged) == d["judged"]
    assert all(len(c["turns"]) == 51 for c in judged.values())
    free = [s for s, c in judged.items() if all(w == 0 for w in c["turns"])]
    assert free == d["chosen"] == [s for s, c in judged.items() if c["wave_free"]]
    assert d["rejected"] == d["judged"] - len(free)
    cfg = {"networks_file": "wave-free-networks.json", "networks": 3, "spinup_s": 300.0, "min_silence_ms": 30.0}
    assert pp.network_seeds(cfg, 311) == free
