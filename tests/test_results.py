"""Result files and their comparison (adapters/results.py)."""
import copy
import json
import math

import numpy as np
import pytest
from scipy import stats

from adapters.metrics import RunMetrics
from adapters.results import (
    STANDARD,
    ResultError,
    compare,
    load,
    main,
    problems,
    report,
    result,
    save,
    standard_metric,
)

RNG = np.random.default_rng(0)
A, B = RNG.normal(1.0, 0.2, 6), RNG.normal(1.3, 0.4, 6)


def make(values=A, seeds=range(6), label="r", metric="m", units="1", **kw):
    base = dict(controller={"name": "c"}, plant={"name": "p", "config": {"k": 1}}, protocol={"duration_s": 1.0},
                precision="float64", seeds=seeds, code={"name": "x"},
                metrics={metric: {"units": units, "definition": "d", "values": list(values)}})
    return result(label, **{**base, **kw})


def summary(mean, sd, n):
    return make(seeds=None, metrics={"m": {"units": "1", "definition": "d", "mean": mean, "sd": sd, "n": n}})


def test_results_from_before_the_rename_still_read(tmp_path):
    old = make() | {"format": "rl-adaptive-dbs-results/1"}
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert load(tmp_path / "old.json") == old


def test_standard_metrics_cover_ours():
    assert set(STANDARD) == set(RunMetrics.__dataclass_fields__)


def test_welch_and_paired_intervals_match_scipy():
    for paired, test in ((False, stats.ttest_ind(B, A, equal_var=False)), (True, stats.ttest_rel(B, A))):
        row = compare(make(A), make(B), paired=paired)["metrics"]["m"]
        want = test.confidence_interval(0.95)
        assert row["ci"] == pytest.approx([want.low, want.high])
        assert row["delta"] == pytest.approx(B.mean() - A.mean())


def test_a_mean_sd_n_compares_like_its_values():
    full = compare(make(A), make(B))["metrics"]["m"]
    short = compare(summary(A.mean(), A.std(ddof=1), 6), make(B))["metrics"]["m"]
    assert short["ci"] == pytest.approx(full["ci"]) and short["delta"] == pytest.approx(full["delta"])


def test_pairing_follows_seeds_not_order():
    flipped = make(B[::-1], seeds=list(range(6))[::-1])
    assert compare(make(A), flipped, paired=True)["metrics"]["m"]["ci"] == \
        pytest.approx(compare(make(A), make(B), paired=True)["metrics"]["m"]["ci"])


def test_pairing_needs_the_same_plant_and_seeds():
    with pytest.raises(ResultError, match="same seeds"):
        compare(make(A), make(B, seeds=range(1, 7)), paired=True)
    with pytest.raises(ResultError, match="same plant"):
        compare(make(A), make(B, plant={"name": "p", "config": {"k": 2}}), paired=True)


def test_no_interval_without_spread_or_with_one_run():
    row = compare(make([0.1] * 6), make([0.1 + 1e-17] * 6), paired=True)["metrics"]["m"]
    assert row["ci"] is None and row["delta"] == 0.0 and "no spread" in row["reading"]
    row = compare(summary(1.0, None, 1), make(B))["metrics"]["m"]
    assert row["ci"] is None and "one run" in row["reading"]


@pytest.mark.parametrize("shift,reading", [(5.0, "B higher"), (-5.0, "B lower"), (0.0, "no clear difference")])
def test_reading(shift, reading):
    assert compare(make(A), make(A[::-1] + shift))["metrics"]["m"]["reading"] == reading


def test_what_cannot_be_compared_is_said():
    c = compare(make(A), make(B, units="uV"))
    assert "units differ" in c["metrics"]["m"]["skipped"]
    c = compare(make(A), make([math.nan, *B[1:]], metrics={
        "m": {"units": "1", "definition": "d", "values": [None, *B[1:]]}, "z": {"units": "1", "definition": "d", "values": list(B)}}))
    assert "undefined for 1 of 6 seeds in B" in c["metrics"]["m"]["skipped"]
    assert c["metrics"]["z"]["skipped"] == "only in B"
    other = make(B)
    other["metrics"]["m"]["definition"] = "another"
    assert "defined differently" in report(compare(make(A), other))


def test_differing_settings_are_listed():
    c = compare(make(A), make(B, plant={"name": "p", "config": {"k": 2}}, precision="float32"))
    assert {"setting": "plant.config.k", "a": 1, "b": 2} in c["settings"]
    assert {"setting": "precision", "a": "float64", "b": "float32"} in c["settings"]
    c = compare(make(A), make(B, plant={"name": "q", "config": {"k": 2}}))
    assert c["settings"] == [{"setting": "plant", "a": "p", "b": "q"}]
    assert "plants differ" in report(c)


def test_a_named_protocol_hides_nothing():
    a, b = (make(protocol={"duration_s": d, **extra}) for d, extra in ((1.0, {}), (2.0, {"name": "x"})))
    assert [s["setting"] for s in compare(a, b)["settings"]] == ["protocol.duration_s", "protocol.name"]


def test_undefined_values_are_null_and_the_file_round_trips(tmp_path):
    m = standard_metric("mean_amplitude", [1.0, math.nan], signal="s", signal_units="uV", amplitude_units="mA")
    assert m["values"] == [1.0, None] and m["units"] == "mA"
    r = make(seeds=[3, 4], metrics={"mean_amplitude": m}, plant={"name": "p", "range": (np.float64(1.0), 2)})
    assert load(save(r, tmp_path / "r.json")) == r
    assert r["plant"]["range"] == [1.0, 2]


@pytest.mark.parametrize("edit,message", [
    (lambda r: r.update(format="other"), "format must be"),
    (lambda r: r.pop("precision"), "precision must be text"),
    (lambda r: r.pop("plant"), "plant must be an object"),
    (lambda r: r["protocol"].clear(), "protocol.duration_s"),
    (lambda r: r.update(seeds=[0] * 6), "different whole numbers"),
    (lambda r: r.pop("seeds"), "needs a valid `seeds` list"),
    (lambda r: r["metrics"]["m"]["values"].pop(), "5 values for 6 seeds"),
    (lambda r: r["metrics"]["m"].update(mean=1.0), "not both"),
    (lambda r: r["metrics"]["m"].pop("units"), "units must be text"),
    (lambda r: r["metrics"].update(m={"units": "1", "definition": "d", "mean": 1.0}), "or mean, sd and n"),
    (lambda r: r["metrics"].update(m={"units": "1", "definition": "d", "mean": 1.0, "sd": -1, "n": 3}), "sd must be"),
])
def test_problems_are_named(edit, message):
    r = copy.deepcopy(make())
    edit(r)
    assert any(message in p for p in problems(r)), problems(r)


def test_command(tmp_path, capsys):
    a, b = (str(save(make(v), tmp_path / f"{n}.json")) for n, v in (("a", A), ("b", B + 5)))
    assert main(["compare", a, b, "--paired", "--json", str(tmp_path / "c.json")]) == 0
    assert "B higher" in capsys.readouterr().out
    assert json.loads((tmp_path / "c.json").read_text())["metrics"]["m"]["reading"] == "B higher"
    assert main(["check", a]) == 0
    (tmp_path / "nan.json").write_text('{"x": NaN}')
    assert main(["check", str(tmp_path / "nan.json")]) == 2
    assert "write null" in capsys.readouterr().err
    assert main(["compare", a, str(tmp_path / "missing.json")]) == 2
