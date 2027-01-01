"""The wave-free start of the Popovych et al. 2017 (PLOS ONE) panels."""
import json

import numpy as np
import pytest

from adapters import popovych2017pulsatile_panels as pp
from adapters import popovych2019_panels as base
from adapters import wave_free
from plants.parkinsons.popovych2017pulsatile import NUMERICS, STRONG, WEAK
from plants.parkinsons.popovych2019 import Network, NetworkParams

CFG = {"networks": 3, "spinup_s": 300.0, "min_silence_ms": 30.0, "networks_files": {"strong": "nets.json"}}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("POPOVYCH_CACHE", str(tmp_path / "other"))        # restored after the test
    monkeypatch.setenv("POPOVYCH2017P_CACHE", str(tmp_path))
    return tmp_path


def write(folder, **kw):
    d = {"network": wave_free.overrides(STRONG), "chosen": [402, 405, 411], "complete": True, "first_candidate": 401,
         "spinup_s": 300.0, "min_silence_ms": 30.0, **kw}
    (folder / "nets.json").write_text(json.dumps(d))


def test_the_strong_network_is_the_one_in_its_list():
    # g_GS 1.7, period 110 ms, nothing else
    assert wave_free.overrides(STRONG) == {"g_gs": 1.7, "filter_period_ms": 110.0}
    assert NetworkParams(**wave_free.overrides(STRONG)) == STRONG


def test_which_networks_a_condition_runs_on(folder, monkeypatch):
    monkeypatch.setattr(base, "LISTS", folder)                           # where the lists are looked up
    write(folder)
    assert pp.network_seeds(CFG, "strong", 401) == [402, 405, 411]
    assert pp.network_seeds({**CFG, "networks": 1}, "strong", 401) == [402]       # the delay sweeps: the first one
    assert pp.network_seeds(CFG, "weak", 401) == [401, 402, 403]                  # not chosen
    assert pp.network_seeds({**CFG, "networks_files": {}}, "strong", 0) == [0, 1, 2]
    with pytest.raises(ValueError, match="chosen"):
        pp.network_seeds({**CFG, "networks": 4}, "strong", 401)
    for bad in ({"complete": False}, {"first_candidate": 301}, {"spinup_s": 600.0}, {"network": wave_free.overrides(WEAK)},
                {"min_silence_ms": 40.0}, {"chosen": [402, 405]}):
        write(folder, **bad)
        with pytest.raises(ValueError, match="doesn't fit"):
            pp.network_seeds({**CFG, "networks": 1}, "strong", 401)


def test_runs_start_from_the_searchs_saved_state(folder, monkeypatch):
    d = wave_free.spun_up(STRONG, 402, 0.4, folder)                      # what the search saves
    files = set(folder.glob("*.npz"))
    starts = []
    real = Network.advance
    monkeypatch.setattr(Network, "advance", lambda self, *a: (starts.append(self.y.copy()) if not self.k else None, real(self, *a))[1])
    cond = {"coupling": "strong", "law": "ldf", "waveform": "smooth", "K": 1.0, "tau_ms": 50.0}
    task = {"spinup_s": 0.4, "t_stim_s": 0.2, "t_from_s": 0.3, "t_end_s": 0.4, "min_silence_ms": 30.0,
            "condition": cond, "network_seed": 402}
    out = pp.simulate(task)
    assert len(files) == 1 and set(folder.glob("*.npz")) == files        # loaded, not simulated again
    assert np.array_equal(starts[0], d["y"]) and NUMERICS.steps_per_ms == 52
    assert "wave_share" in out


def test_a_changed_rule_reuses_no_result():
    assert set(wave_free.CODE) <= set(pp.CODE)


def test_the_published_list_is_the_search_at_this_coupling():
    # both 2017 papers use this coupling, so one search serves both, under each paper's own file name
    d, other = (json.loads((base.LISTS / f"wave-free-{n}.json").read_text()) for n in ("strong", "synchronized"))
    assert d == other and d["network"] == wave_free.overrides(STRONG)
    cfg = {**CFG, "networks_files": {"strong": "wave-free-strong.json"}}
    assert pp.network_seeds(cfg, "strong", 401) == d["chosen"] == [401, 404, 405]
