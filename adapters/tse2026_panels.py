"""pawtrace panel entries for Tse, Ermentrout & Rubin 2026 (`fn(config, seed) -> series`).

fig3      rate model: what switching on the STN does to Proto's rhythm, without and with the 16 ms delay
fig4      rate model: amplitude, frequency and phase over drive, connection strength and delay
examples  single cells: fixed points of the time-to-spike map and where the cells settle (Fig. 6-8, S4)
sweeps    single cells: locked phases over Table 3's ranges (Fig. 9, S5)

The spiking network (Fig. 10-13) isn't included, so it has no entry.
Seeds draw the rate model's start; the single cells have nothing random. Work goes to a process pool of
ADAPTIVE_DBS_WORKERS workers (default 1). Grids, run length and thresholds come in `config`.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from plants.parkinsons.tse2026 import (
    EXAMPLES, TABLE3, RateModel, RateParams, fixed_points, oscillation, random_start, spike_phases,
)


def _table(d: dict) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _curve(x, y) -> dict:
    return {"x": np.asarray(x, float).tolist(), "y": np.asarray(y, float).tolist(), "kind": "curve"}


def _map(fn, tasks: list) -> list:
    workers = int(os.environ.get("ADAPTIVE_DBS_WORKERS") or 1)
    if workers < 2:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fn, tasks, chunksize=max(1, len(tasks) // (8 * workers))))


# ---------------------------------------------------------------- rate model


def _simulate(task) -> tuple[dict, np.ndarray]:
    params, config, seed = task
    start = {"targets": random_start(seed), "zero": np.zeros(4)}[config["start"]]
    model = RateModel(params, start, config["dt_ms"])
    rates = model.run(config["end_ms"])
    m = oscillation(rates[-round(config["window_ms"] / config["dt_ms"]):], config["dt_ms"])
    if config["amplitude"] == "half":
        m["amplitude"] /= 2.0
    m["mean"] = rates[-round(config["window_ms"] / config["dt_ms"]):].mean(axis=0)
    return m, rates


def _measure(task) -> dict:
    return _simulate(task)[0]


def fig3(config: dict, seed: int) -> dict:
    cases = {"none": RateParams(g_proto_stn=0.0), "d0": RateParams(stn_on_ms=config["on_ms"]),
             "d16": RateParams(stn_on_ms=config["on_ms"], delay_ms=16.0)}
    f, out = {}, {}
    every = round(1.0 / config["dt_ms"])
    for name, p in cases.items():
        m, rates = _simulate((p, config, seed))
        f |= {f"{name}_amplitude": m["amplitude"], f"{name}_hz": m["hz"], f"{name}_phase": m["phase"]}
        f |= {f"{name}_mean_{pop}": v for pop, v in zip(("stn", "proto", "fsi", "d2"), m["mean"], strict=True)}
        shown = rates[900 * every - 1 : 1500 * every : every]
        t = np.arange(len(shown)) + 900.0
        out |= {f"{name}_proto": _curve(t, shown[:, 1]), f"{name}_stn": _curve(t, shown[:, 0])}
    f["d0_over_none"] = f["d0_amplitude"] / f["none_amplitude"] if f["none_amplitude"] > 0 else float("nan")
    f["d16_over_none"] = f["d16_amplitude"] / f["none_amplitude"] if f["none_amplitude"] > 0 else float("nan")
    return out | {"features": _table(f)}


def one_window(on) -> bool:
    """Quiet at both ends and active in exactly one stretch between them."""
    on = np.asarray(on, bool)
    return bool(not on[0] and not on[-1] and np.sum(np.diff(on.astype(int)) == 1) == 1)


def largest_rise(z: np.ndarray) -> float:
    """Largest step up along the last axis; 0 or less when it never rises."""
    return float(np.max(np.diff(z, axis=-1)))


def fig4(config: dict, seed: int) -> dict:
    grid, floor = config["grid"], config["floor"]
    drive, g, hd, hg, delay, dg = (grid[k] for k in ("drive", "g", "hopf_drive", "hopf_g", "delay", "delay_g"))
    if len(delay) != 5:
        raise ValueError("fig4 takes five delays: two short, one middle, two long")
    tasks = [RateParams(drive_proto=float(i), g_proto_stn=float(x)) for i in drive for x in g]
    tasks += [RateParams(drive_proto=float(i), g_proto_stn=float(x)) for x in hg for i in hd]
    tasks += [RateParams(delay_ms=float(d), g_proto_stn=float(x)) for d in delay for x in dg]
    m = _map(_measure, [(p, config, seed) for p in tasks])
    amp, hz, phase = (np.array([r[k] for r in m]) for k in ("amplitude", "hz", "phase"))
    a, b = len(drive) * len(g), len(hd) * len(hg)
    za, zh, zc = amp[:a].reshape(len(drive), len(g)), amp[a:a + b].reshape(len(hg), len(hd)), amp[a + b:].reshape(len(delay), len(dg))
    pc = phase[a + b:].reshape(zc.shape)
    beats = amp[:a] >= floor
    f = {"largest_rise_with_g": largest_rise(za), "oscillating_share": beats.mean(),
         "amplitude_at_g0_min": za[:, 0].min(),
         "hz_min": hz[:a][beats].min() if beats.any() else np.nan, "hz_max": hz[:a][beats].max() if beats.any() else np.nan,
         "two_hopf_rows": sum(one_window(row >= floor) for row in zh)}
    for name, rows in (("short", (0, 1)), ("middle", (2,)), ("long", (3, 4))):
        rows = list(rows)
        live = zc[rows] >= floor
        p = pc[rows][live]
        f |= {f"{name}_live_share": live.mean(), f"{name}_phase_min": p.min() if len(p) else np.nan,
              f"{name}_phase_max": p.max() if len(p) else np.nan, f"{name}_amplitude_median": np.median(zc[rows]),
              f"{name}_amplitude_max": zc[rows].max()}
    f["short_largest_rise"] = largest_rise(zc[[0, 1]])
    f["long_largest_fall"] = largest_rise(-zc[[3, 4]])
    out = {"map_amplitude": _table({f"{i:g},{x:g}": za[j, k] for j, i in enumerate(drive) for k, x in enumerate(g)}),
           "map_delay_amplitude": _table({f"{d:g},{x:g}": zc[j, k] for j, d in enumerate(delay) for k, x in enumerate(dg)}),
           "map_delay_phase": _table({f"{d:g},{x:g}": pc[j, k] for j, d in enumerate(delay) for k, x in enumerate(dg)})}
    return out | {"features": _table(f)}


# ---------------------------------------------------------------- single cells


def _in_phase(p) -> np.ndarray:
    p = np.asarray(p, float)
    return (p > -90.0) & (p < 90.0)


def examples(config: dict, seed: int) -> dict:
    cells = {k: replace(c, v_reset=config["lif_reset"]) if k == "LIF" else c for k, c in EXAMPLES.items()}
    cases = {(k.lower(), "square"): c for k, c in cells.items()}
    # S4 Fig: LIF and QIF only, and its caption gives the LIF cell a reset of 0
    cases |= {("lif", "sine"): replace(EXAMPLES["LIF"], v_reset=0.0), ("qif", "sine"): EXAMPLES["QIF"]}
    f = {}
    for (name, shape), c in cases.items():
        points = fixed_points(c, shape, config["points"], config["steps"])
        stable, unstable = ([p for p, ok in points if ok is want] for want in (True, False))
        late = spike_phases(c, 200, shape, config["steps"])[-20:]
        key = name if shape == "square" else f"{name}_sine"
        f |= {f"{key}_stable": len(stable), f"{key}_unstable": len(unstable),
              f"{key}_stable_phase": stable[0] if len(stable) == 1 else np.nan,
              f"{key}_unstable_phase": unstable[0] if len(unstable) == 1 else np.nan,
              f"{key}_late_in_phase": _in_phase(late).mean() if len(late) else np.nan}
    return {"features": _table(f)}


def _stable_phases(task) -> list[float]:
    cell, shape, points, steps = task
    return [p for p, ok in fixed_points(cell, shape, points, steps) if ok]


def sweeps(config: dict, seed: int) -> dict:
    n, shape = config["cells"], config["shape"]
    f, out = {}, {}
    for name, s in TABLE3.items():
        currents, amps = np.linspace(*s.current, n), np.linspace(*s.a, n)
        tasks = [(replace(s.cell, current=float(i), a=float(a)), shape, config["points"], config["steps"])
                 for a in amps for i in currents]
        found = _map(_stable_phases, tasks)
        row = np.repeat(np.arange(n), n)
        phases = np.array([p for ps in found for p in ps])
        where = np.array([r for r, ps in zip(row, found, strict=True) for _ in ps], int)
        key, inside = name.lower(), _in_phase(phases)
        some, low, high = len(phases) > 0, where < n // 2, where >= n - n // 2
        f |= {f"{key}_locked_share": np.mean([len(ps) > 0 for ps in found]),
              f"{key}_in_phase_share": inside.mean() if some else np.nan,
              f"{key}_phase_min": phases.min() if some else np.nan, f"{key}_phase_max": phases.max() if some else np.nan,
              f"{key}_anti_low_a": np.mean(~inside[low]) if low.any() else np.nan,
              f"{key}_anti_high_a": np.mean(~inside[high]) if high.any() else np.nan}
        f[f"{key}_anti_gain"] = f[f"{key}_anti_high_a"] - f[f"{key}_anti_low_a"]
        out[f"phases_{key}"] = _table({f"{amps[k // n]:.6g},{currents[k % n]:.6g},{j}": p for k, ps in enumerate(found) for j, p in enumerate(ps)})
    return out | {"features": _table(f)}
