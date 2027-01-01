"""pawtrace panel entries for Wilson & Moehlis 2015 (`fn(config, seed) -> series`). The two neurons' equations come from similar
work: other open papers that use the same cells.

wilson2015-cells       firing rates and a period, without noise: do they fit the printed ones?
wilson2015-clusters    the number of clusters the paper's conditions guarantee at the settings it names
wilson2015-lyapunov    the sign of the average Lyapunov exponent
wilson2015-fig2        shares of noisy thalamic neurons per cluster
wilson2015-fig7        the same with a common sinusoidal input
wilson2015-fig8        the same with synapses
wilson2015-fig11       shares of noisy Hodgkin-Huxley neurons per cluster

Only the population panels (Figs. 2, 7, 8, 11) use the seed. Threads: SCRUFF_WIDTH.

Config: `tau_r_scale` (1 or 0.4), `method` ("next": time the next spike; "lasting": the 12th), `M` (phase bins),
`total_ms`, `start` ("uniform", "sync"), `syn_sign` (+1 adds the synaptic current as in Eq. 9, -1 subtracts it).

Shares pool 50 snapshots, one every m-th pulse, where m is the number of clusters the paper names. If the cells repeat over another number of
pulses, one group shows up at several phases and is counted at each: see Fig. 8 in the plant's README.
"""
from __future__ import annotations

import os
from dataclasses import replace

import numba
import numpy as np

from plants.parkinsons.wilson2015 import (
    HODGKIN_HUXLEY,
    THALAMIC,
    clusters,
    cycle,
    density_before_pulse,
    locking,
    lyapunov,
    noise_curve,
    population,
    pulse_curve,
    settling,
    steady_state,
    stochastic_matrix,
    trough_shares,
)
from plants.parkinsons.wilson2015.params import MAX_CLUSTERS, SYN

# (S in uA/uF, Hz, clusters the paper names)
TC_POINTS = ((110, 63, 1), (110, 83, 4), (110, 94, 3), (110, 120, 2), (50, 119, 2), (50, 180, 3), (200, 180, 2))
HH_POINTS = ((10, 127, 3), (10, 175, 2), (10, 260, 3))
LE_POINTS = ((208, 120), (206, 290), (50, 119), (50, 180))
LE_EPS = {"tc": 0.1, "hh": 0.15}
SHARES = {"tc_83": (0.27, 0.25, 0.25, 0.23), "tc_94": (0.34, 0.33, 0.33), "tc_120": (0.52, 0.48),
          "sine_94": (0.32, 0.35, 0.33), "sine_83": (0.26, 0.26, 0.25, 0.23), "syn_180": (0.5, 0.5),
          "hh_127": (0.34, 0.33, 0.33), "hh_175": (0.51, 0.49), "hh_260": (0.33, 0.33, 0.34)}
GRID = {"tc_S": range(10, 251, 10), "hh_S": range(1, 24), "hz": range(60, 301, 4), "le_hz": range(60, 301, 5)}  # ours
N, SNAPSHOTS, DISCARD_MS = 1000, 50, 500.0


def _cell(which: str, config: dict):
    q = HODGKIN_HUXLEY if which == "hh" else replace(THALAMIC, tau_r_scale=float(config["tau_r_scale"]))
    if "SCRUFF_WIDTH" in os.environ:
        numba.set_num_threads(min(int(os.environ["SCRUFF_WIDTH"]), numba.config.NUMBA_NUM_THREADS))
    return q


def _table(d: dict) -> dict:
    return {"x": [str(k) for k in d], "y": [float(v) for v in d.values()], "kind": "table"}


def _pulse(cyc, S, config):
    return pulse_curve(cyc, float(S), spikes={"next": 1, "lasting": 12}[config["method"]])


def cells(config: dict, seed: int) -> dict:
    tc, hh = _cell("tc", config), _cell("hh", config)
    return {"features": _table({"hh_hz": cycle(hh).rate_hz, "tc_hz": cycle(tc).rate_hz, "tc_period_ms": cycle(tc.at(5.0)).T})}


def clusters_panel(config: dict, seed: int) -> dict:
    f, maps = {}, {}
    for which, points in (("tc", TC_POINTS), ("hh", HH_POINTS)):
        cyc = cycle(_cell(which, config))
        for S, hz, m in points:
            curve, step = _pulse(cyc, S, config), cyc.rate_hz / hz
            f[f"{which}_{S}_{hz}"] = clusters(curve, step, MAX_CLUSTERS) or 0
            k = locking(curve, step, m)
            f |= {f"{which}_{S}_{hz}_stable": len(k.stable), f"{which}_{S}_{hz}_unstable": len(k.unstable),
                  f"{which}_{S}_{hz}_monotonic": k.monotonic}
        for S in GRID[f"{which}_S"]:  # for the reader: no check uses the map
            curve = _pulse(cyc, S, config)
            maps |= {f"{which},{S},{hz}": clusters(curve, cyc.rate_hz / hz, MAX_CLUSTERS, grid=1000) or 0 for hz in GRID["hz"]}
    return {"map": _table(maps), "features": _table(f)}


def _density(cyc, curve, Z, hz, eps, M):
    """(steady density just before a pulse, the matrix from pulse to pulse)."""
    tau = 1000.0 / hz
    P = stochastic_matrix(curve, Z, 1.0 / cyc.T, tau, eps, 1, M)
    return density_before_pulse(steady_state(P), Z, 1.0 / cyc.T, tau, eps), P


def lyapunov_panel(config: dict, seed: int) -> dict:
    M, f, maps = int(config["M"]), {}, {}
    cyc = cycle(_cell("tc", config))
    Z = noise_curve(cyc)
    for S, hz in LE_POINTS:
        curve = _pulse(cyc, S, config)
        f[f"tc_{S}_{hz}"] = lyapunov(_density(cyc, curve, Z, hz, LE_EPS["tc"], M)[0], curve)
        f[f"tc_{S}_{hz}_half_M"] = lyapunov(_density(cyc, curve, Z, hz, LE_EPS["tc"], M // 2)[0], curve)
    cyc = cycle(_cell("hh", config))
    Z = noise_curve(cyc)
    for S in GRID["hh_S"]:
        curve = _pulse(cyc, S, config)
        maps |= {f"hh,{S},{hz}": lyapunov(_density(cyc, curve, Z, hz, LE_EPS["hh"], M // 2)[0], curve) for hz in GRID["le_hz"]}
    f["hh_max"] = max(maps.values())
    return {"map": _table(maps), "features": _table(f)}


def _shares(config: dict, seed: int, runs: dict) -> dict:
    """runs: name -> (cell, S, Hz, eps^2, clusters, extra arguments)."""
    f, out = {}, {}
    for name, (which, S, hz, eps2, m, extra) in runs.items():
        cyc = cycle(_cell(which, config))
        total = float(config["total_ms"]) + (DISCARD_MS if "K" in extra else 0.0)
        x = population(cyc, float(S), float(hz), eps2**0.5, N=N, total_ms=total, every=m, snapshots=SNAPSHOTS, seed=seed,
                       start=config["start"], **extra)
        got, lost = trough_shares(x.phases), float(np.mean(np.isnan(x.phases)))
        f |= {f"{name}_peaks": len(got), f"{name}_rate_hz": x.rate_hz, f"{name}_lost": lost}
        f |= {f"{name}_share{i + 1}": v for i, v in enumerate(sorted(got, reverse=True))}
        if name in SHARES:  # the largest gap between sorted shares; 1 if the number of clusters is wrong or phases are missing
            ok = len(got) == m and lost < 0.01
            f[f"{name}_gap"] = np.abs(np.sort(got) - np.sort(SHARES[name])).max() if ok else 1.0
        if not extra:  # what the theory expects at this noise, for the reader
            P = _density(cyc, _pulse(cyc, S, config), noise_curve(cyc), hz, eps2**0.5, 400)[1]
            slow = min(settling(P), 1.0 - 1e-12)
            f[f"{name}_settling_s"] = -1.0 / hz / np.log(slow)
        h = np.histogram(x.phases, bins=100, range=(0, 1), density=True)
        out[f"{name}_density"] = {"x": ((h[1][1:] + h[1][:-1]) / 2).tolist(), "y": h[0].tolist(), "kind": "curve"}
    return out | {"features": _table(f)}


def fig2(config: dict, seed: int) -> dict:
    return _shares(config, seed, {f"tc_{hz}": ("tc", 110, hz, 0.05, m, {}) for hz, m in ((63, 1), (83, 4), (94, 3), (120, 2))})


def fig7(config: dict, seed: int) -> dict:
    return _shares(config, seed, {f"sine_{hz}": ("tc", 110, hz, 0.02, m, {"sine": 0.1}) for hz, m in ((94, 3), (83, 4))})


def fig8(config: dict, seed: int) -> dict:
    K = float(config["syn_sign"]) * SYN["K"]
    return _shares(config, seed, {"syn_180": ("tc", 200, 180, 0.02, 2, {"K": K, "first_ms": DISCARD_MS})})


def fig11(config: dict, seed: int) -> dict:
    return _shares(config, seed, {f"hh_{hz}": ("hh", 10, hz, 0.3, m, {}) for hz, m in ((86, 1), (127, 3), (175, 2), (260, 3))})
