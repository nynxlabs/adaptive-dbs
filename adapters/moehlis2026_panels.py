"""pawtrace panel entries for Moehlis, Zimet & Rajabi 2026 (`fn(config, seed) -> series`).

moehlis2026-pairs        Table 1, Figs. 2-3: optimal stimuli with and without charge balance, growth of a phase difference
moehlis2026-population   Table 2, Figs. 4-8: coupled noisy neurons, event-triggered stimulation, energy and order parameter

The first has no randomness. In the second, pawtrace seed s runs realizations 1000 s to 1000 s + 99, the same noise for
every case; the networks and currents have their own seed. Every setting is in the panel's config. Processes: SCRUFF_WIDTH.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from adapters.interface import SignalNeed
from adapters.pairing import Adapter
from adapters.phase_response import PhaseResponse
from controllers.parkinsons.zimet2025 import EventTriggeredStimulus, staircase
from controllers.parkinsons.moehlis2026 import charge_balanced_stimulus, matched_without_charge_balance
from plants.parkinsons.moehlis2026 import (
    AMPLITUDE_UNITS,
    MEAN_V,
    MoehlisPlant,
    PopulationConfig,
    cycle,
    fitted_exponent,
    phase_difference,
)


def response() -> PhaseResponse:
    return cycle().phase_response()


def _limit(u_max: float | None) -> float:
    return math.inf if u_max is None else float(u_max)


def _table(d: dict[str, float]) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _curve(x, y, points: int = 400) -> dict:
    k = max(1, len(x) // points)
    return {"x": np.asarray(x, dtype=float)[::k].tolist(), "y": np.asarray(y, dtype=float)[::k].tolist(), "kind": "curve"}


def pairs(config: dict, seed: int) -> dict:
    """Config: beta, u_max (None: no limit), phi0, cycles, steps."""
    prc = response()
    f, out = {"period_ms": prc.period_ms}, {}
    for u_max in config["u_max"]:
        key = "free" if u_max is None else f"{u_max:g}"
        cb = charge_balanced_stimulus(prc, config["beta"], _limit(u_max), steps=config["steps"])
        ncb = matched_without_charge_balance(cb)
        t, phi = phase_difference(prc, cb.u, cb.duration_ms, config["phi0"], config["cycles"])
        fit = fitted_exponent(t, phi)
        f |= {f"{key}_lambda": cb.lyapunov, f"{key}_beta_ncb": ncb.beta, f"{key}_e_cb": cb.energy, f"{key}_e_ncb": ncb.energy,
              f"{key}_ratio": cb.energy / ncb.energy, f"{key}_fit": fit, f"{key}_fit_over_calc": fit / cb.lyapunov,
              f"{key}_peak": np.abs(cb.u).max(), f"{key}_charge": abs(cb.charge[-1]), f"{key}_charge_ncb": np.trapezoid(ncb.u, ncb.times_ms),
              f"{key}_roots": cb.roots, f"{key}_roots_ncb": ncb.roots}
        out |= {f"u_cb_{key}": _curve(cb.times_ms, cb.u), f"u_ncb_{key}": _curve(ncb.times_ms, ncb.u), f"phi_{key}": _curve(t, phi)}
    return out | {"features": _table(f)}


def simulate(amplitudes: np.ndarray | None, population: dict, config: dict, seed: int, order: bool) -> dict:
    """One realization. `amplitudes=None` leaves the population alone."""
    a = np.zeros(1) if amplitudes is None else amplitudes
    hold = config["hold_ms"]
    plant = MoehlisPlant(PopulationConfig(**population), seed, max_current=max(1.0, float(np.abs(a).max())), hold_ms=hold)
    controller = EventTriggeredStimulus(a, signal=SignalNeed(MEAN_V, "mV"),
                                        threshold=math.inf if amplitudes is None else config["threshold_mv"],
                                        amplitude_units=AMPLITUDE_UNITS, control_period_s=hold / 1000.0, trigger=config["trigger"])
    pair = Adapter(controller, plant)
    pair.reset(seed)
    every = round(config["order_every_ms"] / hold)
    energy, mean_v, r, unphased = 0.0, [], [], 0
    for k in range(1, round(config["duration_ms"] / hold) + 1):
        rec = pair.step()
        energy += float(np.sum(rec.pulses.amplitude**2 * rec.pulses.pulse_width_ms))
        mean_v.append(rec.observation.latest(MEAN_V))
        if order and k % every == 0:
            value, lost = plant.population.order_parameter()
            r.append(value)
            unphased += lost
    return {"energy": energy, "cycles": controller.started, "mean_v": np.array(mean_v), "r": np.array(r), "unphased": unphased}


def _job(args) -> dict:
    """`simulate` in a worker process: the last argument says whether to send the voltage trace back."""
    *run, keep_trace = args
    out = simulate(*run)
    if not keep_trace:
        out.pop("mean_v")
    return out


def population(config: dict, seed: int) -> dict:
    """Config: `common` (PopulationConfig fields for every case), `cases` (name -> {population, stimulated, order, realizations}),
    beta, u_max, steps, trigger, threshold_mv, hold_ms, duration_ms, order_every_ms, order_from_ms, redraw_currents."""
    prc = response()
    s = charge_balanced_stimulus(prc, config["beta"], _limit(config["u_max"]), steps=config["steps"])
    u = staircase(s.u, s.duration_ms, config["hold_ms"])
    jobs, spans = [], {}
    for name, case in config["cases"].items():
        start = len(jobs)
        for i in range(case["realizations"]):
            pop = config["common"] | case["population"]
            if config["redraw_currents"] and pop.get("i_b_sd"):  # draw_seed also fixes the networks: no case has both uneven
                pop["draw_seed"] = pop.get("draw_seed", 0) + 1 + i
            jobs.append((u if case["stimulated"] else None, pop, config, 1000 * seed + i, case["order"], i == 0))
        spans[name] = slice(start, len(jobs))
    workers = int(os.environ.get("SCRUFF_WIDTH") or 1)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(_job, jobs, chunksize=1))
    else:
        done = [_job(j) for j in jobs]

    f, out = {"cycle_energy": float(np.sum(u**2) * config["hold_ms"]), "cycle_charge": abs(float(np.sum(u) * config["hold_ms"]))}, {}
    late = None
    for name, span in spans.items():
        batch = done[span]
        e = np.array([b["energy"] for b in batch])
        f |= {f"{name}_energy": e.mean(), f"{name}_energy_sd": e.std(ddof=1) if len(e) > 1 else 0.0,
              f"{name}_cycles": np.mean([b["cycles"] for b in batch])}
        v = batch[0]["mean_v"]
        out[f"mean_v_{name}"] = _curve(config["hold_ms"] * np.arange(1, len(v) + 1), v, 1000)
        if config["cases"][name]["order"]:
            r = np.array([b["r"] for b in batch])
            t = config["order_every_ms"] * np.arange(1, r.shape[1] + 1)
            late = t >= config["order_from_ms"]
            f |= {f"{name}_r": np.nanmean(r[:, late]), f"{name}_unphased": sum(b["unphased"] for b in batch)}
            out[f"r_{name}"] = _curve(t, np.nanmean(r, axis=0))
            out[f"r1_{name}"] = _curve(t, r[0])
    return out | {"features": _table(f)}
