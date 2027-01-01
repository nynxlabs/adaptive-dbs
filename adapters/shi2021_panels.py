"""pawtrace panel entries for Shi, Du & Wang 2021 (`fn(config, seed) -> series`).

silent    does the GPe stop firing at I_Str->GPe = -16 (3.1.1, Fig. 2), with 0 as the control
indirect  synchrony and tremor measures against I_Str->GPe, no cortical input (Fig. 3, 6)
cortex    the same against g_min at three input frequencies, no striatal input to the GPe (Fig. 9, 10)

All in the parkinsonian state. Each condition runs `n_runs` networks of `run_ms`, of which the first 500 ms are
dropped (2.5). Run j has the same wiring and starting voltages in every condition, so conditions are compared
pairwise. Rates and synchrony use upward crossings of -10 mV. The mean field potential is the mean voltage, its mean
removed; `peak` divides by the power at all frequencies and `peak30` by that in 0-30 Hz. Those choices
are ours (plants/parkinsons/shi2021/README.md).
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

from adapters.interface import StimCommand
from adapters.synchrony import (TOTAL_BAND, peak_tremor_power, population_spectrum, spike_synchrony,
                                tremor_oscillation_index, voltage_synchrony)
from plants.parkinsons.shi2021 import ShiPlant
from plants.parkinsons.shi2021.params import CELLS, CORTEX_HZ, DISCARD, POPULATIONS, RECORD_MS

MEASURES = ("ss", "sv", "oi", "peak", "peak30")
PLANT_KEYS = ("u_reading", "dt_ms")
RUN_KEYS = ("stage", "n_runs", "run_ms", "workers", "levels", "extra")
SCORED = ("stn", "gpe")                 # the two populations the paper's figures show


def simulate(config: dict, seed: int, **inputs) -> dict[str, float]:
    """One network of `run_ms`, scored after the first 500 ms. A population that doesn't fire in that time gets
    NaN for every measure: what is left in its voltage is input and slow drift, not its activity."""
    if unknown := set(config) - {*PLANT_KEYS, *RUN_KEYS}:
        raise ValueError(f"unknown config keys {sorted(unknown)}")
    ms = float(config["run_ms"])
    plant = ShiPlant({**{k: config[k] for k in PLANT_KEYS if k in config}, **inputs}, seed)
    plant.reset()
    plant.step(ms / 1000.0, StimCommand())
    row = {}
    for p in POPULATIONS:
        spikes = [t[t > DISCARD] for t in plant.spike_times(p)]
        n = sum(map(len, spikes))
        row |= {f"{p}_spikes": n, f"{p}_active": sum(len(t) > 0 for t in spikes),
                f"{p}_rate": n / CELLS / ((ms - DISCARD) / 1000.0)}
        if p in SCORED:
            v = plant.voltages(p)[:, round(DISCARD / RECORD_MS):]
            f, power = population_spectrum(v.mean(axis=0), RECORD_MS, remove_mean=True)
            row |= {f"{p}_ss": spike_synchrony(spikes, DISCARD, ms), f"{p}_sv": voltage_synchrony(v),
                    f"{p}_oi": tremor_oscillation_index(f, power),
                    f"{p}_peak": peak_tremor_power(f, power, total_band=(0.0, np.inf)),
                    f"{p}_peak30": peak_tremor_power(f, power, total_band=TOTAL_BAND)}
            if n == 0:
                row |= {f"{p}_{m}": float("nan") for m in MEASURES}
    return row


def run_seeds(seed: int, n: int) -> list[int]:
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([2021, seed]).spawn(n)]


def run_conditions(config: dict, seed: int, conditions: dict[str, dict]) -> dict[str, dict[str, np.ndarray]]:
    """{condition: {measure: one value a run}}."""
    seeds = run_seeds(seed, int(config["n_runs"]))
    jobs = [(name, s) for s in seeds for name in conditions]
    rows: dict[tuple, dict] = {}
    progress = os.environ.get("SCRUFF_PROGRESS")
    with ThreadPoolExecutor(int(config.get("workers", 1))) as pool:
        for job, row in zip(jobs, pool.map(lambda j: simulate(config, j[1], **conditions[j[0]]), jobs)):
            rows[job] = row
            if progress:
                Path(progress).write_text(f"{len(rows)}/{len(jobs)}\n")
    return {c: {k: np.array([rows[c, s][k] for s in seeds], dtype=float) for k in rows[c, seeds[0]]} for c in conditions}


def lower_bound(d: np.ndarray) -> float:
    """Lower end of the 95% interval (Student's t) of a mean over runs. Above 0: a clear rise. NaN if any run is."""
    d = np.asarray(d, dtype=float)
    if d.size < 2:
        return float("nan")
    return float(d.mean() - stats.t.ppf(0.975, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size))


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


def _series(runs: dict, derived: dict) -> dict:
    flat = {f"{c}/{k}": v for c, m in runs.items() for k, v in m.items()}
    return {"features": _table({k: v.mean() for k, v in flat.items()}),
            "sd": _table({k: v.std(ddof=1) if v.size > 1 else 0.0 for k, v in flat.items()}),
            "undefined_runs": _table({k: np.isnan(v).sum() for k, v in flat.items() if k.split("_")[-1] in MEASURES}),
            "derived": _table(derived)}


# ---------------------------------------------------------------- the first test

def silent(config: dict, seed: int) -> dict:
    """`extra`: more values of I_Str->GPe to describe beside the two. Silence at -16 means something only if the
    GPe fires at 0, so the count is NaN, which fails our check, if any control run has no GPe spike."""
    levels = [0.0, -16.0, *map(float, config.get("extra", ()))]
    runs = run_conditions(config, seed, {f"str{x:g}": {"i_str_gpe": x} for x in levels})
    off, on = runs["str-16"], runs["str0"]
    fires = (on["gpe_spikes"] > 0).all()
    return _series(runs, {"gpe_spikes_at_-16": off["gpe_spikes"].sum() if fires else float("nan"), "runs_with_gpe_spikes_at_-16": (off["gpe_spikes"] > 0).sum(),
                          "gpe_rate_at_0": on["gpe_rate"].mean(), "min_active_gpe_cells_at_0": on["gpe_active"].min()})


# ---------------------------------------------------------------- the sweeps

def _by(runs: dict, names: list[str], key: str) -> np.ndarray:
    """[condition, run]"""
    return np.array([runs[n][key] for n in names])


def first_above(levels, y, threshold: float) -> float:
    """First of `levels`, in the order given, where y is over `threshold`; NaN if none, or if y is undefined
    before one is found."""
    for x, v in zip(levels, y):
        if np.isnan(v):
            break
        if v > threshold:
            return float(x)
    return float("nan")


def indirect(config: dict, seed: int) -> dict:
    """`levels` go from 0 down to -14 and must hold 0, -12 and -14."""
    levels = [float(x) for x in config["levels"]]
    if sorted(levels, reverse=True) != levels or not {0.0, -12.0, -14.0} <= set(levels):
        raise ValueError("levels go down from 0 and hold 0, -12 and -14")
    names = [f"str{x:g}" for x in levels]
    runs = run_conditions(config, seed, {n: {"i_str_gpe": x} for n, x in zip(names, levels)})
    top, knee, end = (runs[f"str{x:g}"] for x in (0.0, -12.0, -14.0))
    d = {f"{p}_{m}_rise": lower_bound(end[f"{p}_{m}"] - top[f"{p}_{m}"]) for p in SCORED for m in ("ss", "sv")}
    d |= {f"stn_{m}_bend": lower_bound((end[f"stn_{m}"] - knee[f"stn_{m}"]) / 2.0 - (knee[f"stn_{m}"] - top[f"stn_{m}"]) / 12.0)
          for m in ("ss", "sv")}
    d |= {f"{p}_peak_passes_0.1_at": first_above(levels, _by(runs, names, f"{p}_peak").mean(axis=1), 0.1) for p in SCORED}
    d |= {f"gpe_over_stn_{m}": lower_bound((_by(runs, names, f"gpe_{m}") - _by(runs, names, f"stn_{m}")).mean(axis=0))
          for m in ("oi", "peak")}
    d["gpe_rate_at_-14"] = end["gpe_rate"].mean()
    curves = {f"{p}_{m}": {"x": levels, "y": _by(runs, names, f"{p}_{m}").mean(axis=1).tolist()}
              for p in SCORED for m in (*MEASURES, "rate")}
    return _series(runs, d) | curves


def cortex(config: dict, seed: int) -> dict:
    """Every rise is from the lowest to the highest of `levels`, and has to hold at all three frequencies."""
    levels = sorted(float(x) for x in config["levels"])
    name = lambda band, g: f"{band}_g{g:g}"  # noqa: E731
    runs = run_conditions(config, seed, {name(b, g): {"g_min": g, "cortex_hz": hz} for b, hz in CORTEX_HZ.items() for g in levels})
    mean = {(b, k): _by(runs, [name(b, g) for g in levels], k).mean(axis=0)
            for b in CORTEX_HZ for k in (f"{p}_{m}" for p in SCORED for m in MEASURES)}
    d = {}
    for p in SCORED:
        for m in ("ss", "sv", "oi", "peak"):
            k = f"{p}_{m}"
            d[f"{k}_rise"] = float(np.min([lower_bound(runs[name(b, levels[-1])][k] - runs[name(b, levels[0])][k]) for b in CORTEX_HZ]))
            d[f"{k}_gamma_over_theta"] = lower_bound(mean["gamma", k] - mean["theta", k])
    d["stn_over_gpe_ss"] = float(np.min([lower_bound(mean[b, "stn_ss"] - mean[b, "gpe_ss"]) for b in CORTEX_HZ]))
    curves = {f"{b}_{p}_{m}": {"x": levels, "y": _by(runs, [name(b, g) for g in levels], f"{p}_{m}").mean(axis=1).tolist()}
              for b in CORTEX_HZ for p in SCORED for m in (*MEASURES, "rate")}
    return _series(runs, d) | curves
