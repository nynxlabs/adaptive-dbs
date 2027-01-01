"""The Leblois 2006 panel entries run and return every value the gates read. Tiny networks, no rate checked."""
import numpy as np
import pytest

from adapters import leblois2006_panels as panels
from plants.parkinsons.leblois2006 import params as p


@pytest.fixture
def tiny(monkeypatch):
    full = panels.detailed
    monkeypatch.setattr(panels, "detailed", lambda d, r: full(d, r, n=40))


def values(out):
    return dict(zip(out["features"]["x"], out["features"]["y"]))


def test_rest(tiny):
    got = values(panels.rest({"warmup_ms": 20, "keep_ms": 100, "quiet_hz": 0.05}, 1))
    assert {"ctx", "str", "stn", "gpi", "th", "str_quiet", "ctx_split", "gpi_split", "gpi_swing"} <= set(got) and np.isfinite(list(got.values())).all()


def test_dopamine(tiny):
    out = panels.dopamine({"warmup_ms": 20, "keep_ms": 600, "dopamine": [0, 20, 100], "swing_min": 0.1}, 1)
    assert {"onset", "hz_20", "hz_0", "swing_20", "swing_100", "size_ratio", "gpi_change_max", "ctx_rise"} <= set(values(out))
    assert out["hz"]["x"] == [0, 20, 100]


def test_selection(tiny):
    cases = [[100, p.H_CTX], [70, p.H_CTX], [20, p.H_CTX], [0, p.H_CTX], [20, 3 * p.H_CTX]]
    got = values(panels.selection({"warmup_ms": 600, "jitter_ms": 200, "choice_min": 0.2, "window_ms": [200, 400], "trials": 2, "cases": cases}, 1))
    assert {"d100_ctx_split", "d70_choice_left", "d20_strong_th_ratio", "gpi_depleted", "ctx_depleted", "wobble_strong"} <= set(got)


def test_reduced_runs():
    g = {"broken": 0.3, "other": 0.2}  # not the paper's four settings
    got = values(panels.reduced_regimes({"onset_delays_ms": [7], "g_str_ctx": g, "settle_ms": 300, "keep_ms": 500, "after_ms": 300}, 0))
    assert {"onset_hz_7ms", "rest_ctx", "broken_split", "broken_split_after", "other_swing", "other_hz"} <= set(got)


def test_a_rhythm_shows_in_the_wobble(monkeypatch):
    """Toy weights with a strong hyperdirect loop: trials start the input at different moments, so averaging can't hide the rhythm."""
    from dataclasses import replace

    from plants.parkinsons.leblois2006 import reduced
    toy = replace(reduced(0.0), g={"gpi_str": 0.0, "th_gpi": 1.0, "ctx_th": 1.0, "stn_ctx": 2.0, "gpi_stn": 6.0, "str_ctx": 0.0},
                  threshold={"ctx": 0.0, "str": 0.0, "gpi": 0.0, "stn": 0.0, "th": -1.0})
    monkeypatch.setattr(panels, "detailed", lambda d, r: toy)
    cases = [[100, p.H_CTX], [70, p.H_CTX], [20, p.H_CTX], [0, p.H_CTX], [20, 3 * p.H_CTX]]
    base = {"warmup_ms": 1000, "window_ms": [200, 400], "trials": 8, "choice_min": 0.2, "cases": cases}
    moved, fixed = (values(panels.selection(base | {"jitter_ms": j}, 1))["d100_gpi_wobble"] for j in (200, 0.5))
    assert fixed == pytest.approx(0, abs=1e-6) and moved > 1.0
