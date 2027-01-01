"""Wave-free starting networks for the 2017 and 2018 Popovych papers: the 2019 search at other couplings."""
import json

import numpy as np
import pytest

from adapters import popovych2017_panels as p17
from adapters import popovych2018_panels as p18
from adapters import popovych2019_panels as base
from adapters import run_pool, wave_free
from plants.parkinsons import popovych2017, popovych2018
from plants.parkinsons.popovych2019 import NetworkParams
from plants.parkinsons.popovych2019.controlled import PlantConfig, spin_up

RULE = {"networks": 3, "spinup_s": 300.0, "min_silence_ms": 30.0}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("POPOVYCH_CACHE", str(tmp_path / "other"))      # restored after the test
    monkeypatch.setenv("RL_DBS_WORKERS", "2")
    return tmp_path


def write(path, network, chosen, first, kw=None):
    kw = kw or {}
    path.write_text(json.dumps({"network": wave_free.overrides(network), "chosen": chosen, "complete": True,
                                "first_candidate": first, "spinup_s": 300.0, "min_silence_ms": 30.0} | kw))


def test_a_network_is_named_by_what_differs_from_2019():
    assert wave_free.overrides(NetworkParams()) == {}
    for net in (popovych2017.SYNCHRONIZED, popovych2018.IRREGULAR, popovych2018.PERIODIC):
        assert NetworkParams(**wave_free.overrides(net)) == net
    assert wave_free.overrides(popovych2017.SYNCHRONIZED) == {"g_gs": 1.7, "filter_period_ms": 110.0}


def test_saved_spin_up_is_the_plants_own_with_its_spikes(cache):
    net = popovych2017.SYNCHRONIZED
    d = wave_free.spun_up(net, 3, 0.5, cache)
    sp = []
    y, f = spin_up(PlantConfig(network=net, spinup_s=0.5), 3, sp)
    assert np.array_equal(d["y"], y) and np.array_equal(d["f"], f)
    stn = sp[0][1] < 200
    assert np.array_equal(d["t"], sp[0][0][stn] - 500.0) and np.array_equal(d["c"], sp[0][1][stn]) and len(d["t"])
    again = wave_free.spun_up(popovych2018.PERIODIC, 3, 0.5, cache)     # another filter period: another file
    assert len(list(cache.glob("*.npz"))) == 2 and np.array_equal(again["y"], y)


@pytest.mark.parametrize("module, name, runner, cond", [
    (popovych2017, "SYNCHRONIZED", p17, {"signal": "constant", "K": 0.0, "t_from_s": 50.0, "t_end_s": 60.0}),
    (popovych2018, "IRREGULAR", p18, {"K": 0.0}),
    (popovych2018, "PERIODIC", p18, {"K": 0.0})])
def test_panels_take_the_chosen_networks_per_coupling(cache, monkeypatch, module, name, runner, cond):
    monkeypatch.setattr(base, "LISTS", cache)
    f = cache / "nets.json"
    cfg = {**RULE, "other_silences_ms": [], "t_stim_s": 20.0, "t_from_s": 50.0, "t_end_s": 60.0,
           "networks_files": {name: "nets.json"}}

    def seeds(coupling):
        return [t["network_seed"] for t in runner.tasks_for(cfg, 401, {**cond, "network": coupling})]

    write(f, getattr(module, name), [403, 407, 420], 401)
    assert seeds(name) == [403, 407, 420]
    assert seeds("WEAK") == [401, 402, 403]                            # not called synchronized: no choice
    for bad in ({"complete": False}, {"first_candidate": 311}, {"spinup_s": 600.0}, {"network": {"g_gs": 9.0}}):
        write(f, getattr(module, name), [403, 407, 420], 401, bad)
        with pytest.raises(ValueError, match="doesn't fit"):
            seeds(name)


def test_search_command_saves_the_states_the_runs_start_from(cache, monkeypatch):
    out = cache / "nets.json"
    args = ["plants.parkinsons.popovych2018:PERIODIC", str(out), "--cache", str(cache), "--first", "0", "--tries", "2",
            "--need", "1", "--spinup-s", "1", "--min-silence-ms", "30"]
    assert wave_free.main(args) == 3                                   # 1 s can't fill the rule's last minute
    d = json.loads(out.read_text())
    assert d["rejected"] == 2 and d["network"] == wave_free.overrides(popovych2018.PERIODIC)
    files = set(cache.glob("*.npz"))
    assert len(files) == 2
    with pytest.raises(SystemExit, match="chosen once"):
        wave_free.main(args)
    y, _ = p18._spun_up({"network": "PERIODIC", "network_seed": 0, "spinup_s": 1.0, "folder": str(cache)})
    assert set(cache.glob("*.npz")) == files and np.isfinite(y).all()  # loaded, not simulated again


def test_wave_share_counts_seconds_with_a_wave():
    def onsets(turns):
        return [np.arange(-5, 105) * 100.0 - 100.0 * turns * j / 200 for j in range(200)]

    assert wave_free.wave_share(onsets(0), 1.0, 9.0) == 0 and wave_free.wave_share(onsets(2), 1.0, 9.0) == 1
    assert np.isnan(wave_free.wave_share([np.zeros(0)] * 200, 1.0, 9.0))


def test_the_runners_reuse_no_result_across_a_change_of_the_rule():
    for runner in (p17, p18):
        assert {"adapters/wave_free.py", "adapters/popovych2019_panels.py"} <= set(runner.CODE)
        assert run_pool.code_hash(runner.CODE)


def test_the_published_2017_list_follows_its_rule():
    name = "wave-free-synchronized.json"
    d = json.loads((base.LISTS / name).read_text())
    assert d["rule"] == base.RULE and d["network"] == wave_free.overrides(popovych2017.SYNCHRONIZED)
    judged = {int(s): c for s, c in d["candidates"].items() if c["judged"]}
    assert list(judged) == [401, 402, 403, 404, 405] and len(judged) == d["judged"]
    assert all(len(c["turns"]) == 51 for c in judged.values())
    free = [s for s, c in judged.items() if all(w == 0 for w in c["turns"])]
    assert free == d["chosen"] == [s for s, c in judged.items() if c["wave_free"]] == [401, 404, 405]
    assert d["rejected"] == d["judged"] - len(free)
    cfg = {**RULE, "networks_files": {"SYNCHRONIZED": name}}
    assert wave_free.network_seeds(cfg, "SYNCHRONIZED", popovych2017.SYNCHRONIZED, 401) == free
