"""The Mirkhani 2025 panel measures on signals with a known answer, and short runs: not a result."""
from __future__ import annotations

import numpy as np
import pytest

from adapters import mirkhani2025_panels as panels


def test_block_measures_on_a_known_signal():
    dt, n_off, n_on, w = 0.001, 1000, 2000, 10
    t = np.arange(n_off + n_on + 1) * dt
    fired = np.zeros((n_off + n_on, 1), bool)
    fired[1100:3000:100] = True
    steps = np.concatenate([[0], np.cumsum(fired[:, 0])])
    r = ((0.2 + 0.01 * steps) * np.exp(1j * (100 * t + 0.05 * steps)))[:, None]
    d = panels.summarize(r, fired, n_off, dt, w)
    assert d["pulses"][0] == 19 and d["prc"][0] == pytest.approx(0.05)       # an advance is positive
    np.testing.assert_allclose(d["post"] - d["pre"], 0.01, atol=1e-12)
    assert d["rho_off"][0] == pytest.approx(0.2) and d["rho_on"][0] > 0.2
    y = np.sin(panels.PHASES)
    np.testing.assert_allclose(panels.central_difference(y, np.pi / 4),
                               np.cos(panels.PHASES) * np.sin(np.pi / 4) / (np.pi / 4), atol=1e-12)


def test_panels_run_and_workers_do_not_change_them():
    cfg = {"noise": "wiener", "settle_s": 0.05, "off_s": 0.2, "on_s": 0.4, "pulse_window_s": 0.01, "chunk": 8,
           "blocks": 2, "rats": 2, "bins": 3, "pulse_sizes_rad": [0.1], "K_over_critical": [0.0, 0.9, 1.0, 1.1, 1.5],
           "realizations": 1, "record_s": 1.0}
    one = panels.blocks(cfg, 0)
    np.testing.assert_equal(panels.blocks({**cfg, "workers": 2}, 0), one)     # empty bins are nan
    assert "R_hi_0.1" in one["features"]["x"]
    assert "low_end_asymmetry_lo_0.1" in panels.coupling(cfg, 0)["features"]["x"]
    assert len(panels.fits(cfg, 0)["rho_by_fit"]["y"]) == 39


def test_scores_on_made_up_blocks():
    """The intervals land on the expected side when the effect is built in, and on the other when reversed."""
    rng = np.random.default_rng(0)
    ph, sizes = panels.PHASES, [0.1]
    noise = rng.normal(0, 0.002, (13, 9, 12))
    arc = np.concatenate([[0.0], 0.02 * np.cos(ph) + 0.005])
    prc = np.concatenate([[0.0], -0.3 * np.sin(ph)])[None, :, None] + rng.normal(0, 0.01, (13, 9, 12))
    x = rng.uniform(0, 1, 4000)
    eff = np.minimum(x, 0.3)
    pulses = [[(x, 0 * x)] + [(x, eff * np.cos(p)) for p in ph] for _ in range(13)]
    f, _ = panels.score_blocks(arc[None, :, None] + noise, prc, pulses, sizes, 10)
    assert all(f[f"{k}_lo_0.1"] > 0 for k in ("extremes", "asymmetry", "dip_amplify", "dip_suppress"))
    assert f["R_hi_0.1"] < -0.8 and abs(f["peak_phase_deg_0.1"]) < 5
    f, _ = panels.score_blocks(-arc[None, :, None] + noise, prc, pulses, sizes, 10)
    assert f["extremes_lo_0.1"] < 0 and f["asymmetry_hi_0.1"] < 0 and f["R_lo_0.1"] > 0.8

    ks = [0.0, 0.9, 1.0, 1.1, 8.0]
    ch = rng.normal(0, 0.002, (5, 3, 24))
    ch[0, 1] += 0.01
    ch[1:4, 1] += 0.1
    ch[1:4, 2] -= 0.1
    g = panels.score_coupling(ch, ks, sizes)
    names = ("suppress_low_end", "suppress_high_end", "amplify_high_end", "low_end_asymmetry")
    assert all(g[f"{k}_lo_0.1"] > 0 for k in names)
    assert g["suppress_low_end_est_0.1"] == pytest.approx(0.05, abs=0.003)
