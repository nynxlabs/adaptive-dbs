"""The panel entries run end to end on small networks and short runs. Nothing here is a result."""
from dataclasses import replace

import pytest

from adapters import ortone2023_panels as panels
from plants.parkinsons.ortone2023 import Layout, full_model, two_loop_model

CONFIG = {"n": 1, "repeats": 2, "keep_ms": 2000, "warmup_ms": 20, "eps": 0.0, "low": 0.9}
DOPAMINE = {"rates": [0.9, 1.0, 1.1], "opto": None, "dopamine": [0.9, 1.1], "loops": 1.0, "helpers": 1.0}
HELPERS = {"D2*": 0.3, "GPTI*": 0.4, "STN*": 0.2}  # made up


def _small(make):
    def build(*args):
        layout = make(*args)
        return Layout(tuple(replace(q, size=q.size // 40) for q in layout.populations),
                      tuple(replace(k, probability=min(0.9, 40 * k.probability)) for k in layout.links))
    return build


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(panels, "full_model", _small(full_model))
    monkeypatch.setattr(panels, "two_loop_model", _small(two_loop_model))


@pytest.mark.parametrize("entry", ["rates", "opto", "dopamine", "loops", "helpers"])
def test_entry_runs_and_repeats(entry, monkeypatch):
    config = CONFIG | {"helper_rates_khz": HELPERS, "dopamine": DOPAMINE[entry]}
    first = getattr(panels, entry)(config, 0)
    assert all(len(s["x"]) == len(s["y"]) and s["kind"] in ("curve", "table") for s in first.values())
    if entry == "rates":
        monkeypatch.setenv("SCRUFF_WIDTH", "3")
        assert panels.rates(config, 0) == first


def test_loops_need_the_helper_rates():
    with pytest.raises(ValueError, match="didn't find"):
        panels.loops(CONFIG | {"helper_rates_khz": dict.fromkeys(HELPERS), "dopamine": 1.0}, 0)


def test_helpers_compare_with_the_right_population(monkeypatch):
    fake = {"D2*": 1.0, "D2": 2.0, "STN*": 9.0, "STN": 3.0, "GPTI*": 40.0, "GPTI-A": 10.0, "GPTI-B": 0.0, "FSN": 5.0}
    seen = {}

    def runs(config, seed, cases, repeats, names, beta):
        seen.update(repeats=repeats, beta=beta)
        return [{k: {"rate": fake[k]} for k in names}]

    monkeypatch.setattr(panels, "_runs", runs)
    table = panels.helpers(CONFIG | {"helper_rates_khz": HELPERS, "dopamine": 1.0}, 0)["features"]
    got = dict(zip(table["x"], table["y"]))
    assert (got["D2*/D2"], got["STN*/STN"], got["GPTI*/GPTI-A"]) == (0.5, 3.0, 4.0) and got["GPTI*/GPTI-B"] != got["GPTI*/GPTI-B"]
    assert seen == {"repeats": 1, "beta": False} and not any("freq" in k for k in got)
