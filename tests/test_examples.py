"""The examples in examples/ run as shown, and the result files next to them stay true."""
import importlib.util
import sys
from pathlib import Path

import pytest

from adapters.results import compare, load, report

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def example(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_main(name, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [name, *map(str, args)])
    example(name).main()


def test_your_controller(tmp_path, monkeypatch, capsys):
    run_main("your_controller", monkeypatch, "--out", tmp_path)
    assert "HoldOn on MockPlant" in capsys.readouterr().out
    mine = load(tmp_path / "mock_hold_on.json")
    # the committed file is what the code beside it gives
    ours, kept = load(tmp_path / "mock_single_threshold.json"), load(EXAMPLES / "results" / "mock_single_threshold.json")
    for key in ("controller", "plant", "protocol", "precision", "seeds"):
        assert ours[key] == kept[key]
    for name, m in kept["metrics"].items():
        assert ours["metrics"][name]["values"] == pytest.approx(m["values"], rel=1e-9), \
            f"{name}: rerun examples/your_controller.py and copy its mock_single_threshold.json"
    assert "paired by seed" in report(compare(kept, mine, paired=True))


def test_your_plant(tmp_path, monkeypatch, capsys):
    run_main("your_plant", monkeypatch, "--out", tmp_path)
    assert "the plant accepts amplitude, on" in capsys.readouterr().out
    r = load(tmp_path / "your_plant_single_threshold.json")
    assert r["metrics"]["biomarker_mean"]["units"] == "uV^2"
    assert all(s > 0 for s in r["metrics"]["suppression"]["values"])


def test_your_traces(tmp_path, monkeypatch):
    run_main("your_traces", monkeypatch, "--out", tmp_path / "t.json")
    m = load(tmp_path / "t.json")["metrics"]
    assert m["pulse_rate_hz"]["values"] == [100.0] * 5
    assert m["energy_per_s"]["values"] == pytest.approx([100 * 2.0**2 * 0.06] * 5)


def test_traces_with_no_pulses_or_missing_references(tmp_path):
    ex = example("your_traces")
    folder = tmp_path / "d"
    ex.demo(folder)
    (folder / "pulses_0.csv").write_text("time_s,amplitude,pulse_width_ms\n")
    info = dict(controller="c", plant="p", code="x", precision="float64", duration_s=5.0, signal="s",
                signal_units="uV", amplitude_units="mA")
    assert ex.score(folder, **info)["metrics"]["energy_per_s"]["values"][0] == 0.0
    (folder / "reference_1.csv").unlink()
    with pytest.raises(SystemExit, match="some seeds have"):
        ex.score(folder, **info)


def test_traces_are_checked_before_scoring(tmp_path, monkeypatch, capsys):
    ex = example("your_traces")
    ex.demo(tmp_path)
    for kind in ("signal", "reference", "pulses"):  # zero-padded names are fine
        (tmp_path / f"{kind}_1.csv").rename(tmp_path / f"{kind}_01.csv")
    info = dict(controller="c", plant="p", code="x", precision="float64", signal="s", signal_units="uV", amplitude_units="mA")
    assert set(ex.score(tmp_path, duration_s=5.0, **info)["seeds"]) == set(range(5))
    with pytest.raises(SystemExit, match="cover 5 s, not 30 s"):
        ex.score(tmp_path, duration_s=30.0, **info)
    with pytest.raises(SystemExit):
        run_main("your_traces", monkeypatch, tmp_path)
    assert "--duration-s, --signal-units, --amplitude-units" in capsys.readouterr().err


def test_a_run_is_scored_after_its_discarded_start():
    from controllers.parkinsons.baselines import NoStim
    from plants.mock import MockPlant
    setup = dict(discard_s=0.5, duration_s=1.0, period_s=0.01)
    trace = example("your_controller").run_scored(NoStim(0.01), MockPlant(), setup, seed=0)
    assert trace.duration_s == pytest.approx(1.0) and trace.records[0].t_start_s == pytest.approx(0.5)


def test_the_template_compares_with_ours():
    text = report(compare(load(EXAMPLES / "results" / "my_numbers.json"),
                          load(EXAMPLES / "results" / "mock_single_threshold.json")))
    assert "suppression" in text and "plants differ" in text
