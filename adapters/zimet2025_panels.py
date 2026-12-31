"""pawtrace panel entries for Zimet, Rajabi & Moehlis 2025 (`fn(config, seed) -> series`).

zimet2025-pairs        Tables 1-4 and Figs. 2-5: optimal stimuli, Lyapunov exponents and energy for neuron pairs
zimet2025-fig6         Fig. 6: the optimal stimulus as beta grows
zimet2025-population   Figs. 7-11: 100 coupled noisy neurons, event-based stimulation, energy and order parameter

The first two have no randomness. In the third, pawtrace seed s runs realizations 100 s to 100 s + 99, the same
noise for every stimulus. Config: `steps` (integration steps per cycle), `cycles` ("saturation" or a number),
`dt_ms`, `noise`, `trigger`, `beta`. The third runs in as many processes as the environment variable
SCRUFF_WIDTH says, or one.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from adapters.interface import SignalNeed
from adapters.pairing import Adapter
from adapters.phase_response import PhaseResponse
from controllers.parkinsons.zimet2025 import EventTriggeredStimulus, OptimalStimulus, optimal_stimulus, staircase
from plants.parkinsons.zimet2025 import (
    AMPLITUDE_UNITS,
    MEAN_V,
    PopulationConfig,
    ZimetPlant,
    cycle,
    reduced_cycle,
    run_pair,
    sinusoidal,
    sniper,
)
from plants.parkinsons.zimet2025.params import DURATION_MS

# beta and phi(0): Fig. 2-5 captions; u_max: Tables 1-4; the two large betas: Fig. 6 caption
CASES = {
    "sin": {"beta": 2.0, "phi0": 0.1, "u_max": (0.5, 0.35, 0.2), "large": (5.0, 20.0)},
    "sniper": {"beta": 2.0, "phi0": 0.1, "u_max": (0.5, 0.35, 0.2), "large": (5.0, 20.0)},
    "hh": {"beta": 2.0, "phi0": 0.1, "u_max": (0.4, 0.3, 0.2), "large": (5.0, 20.0)},
    "rhh": {"beta": 9.0, "phi0": 0.001, "u_max": (2.5, 1.5, 0.5), "large": (20.0, 40.0)},
}
THRESHOLD_MV = -30.0  # Fig. 7-9 captions
ORDER_EVERY_MS = 10.0  # Fig. 11 caption
HOLD_MS = 0.05  # ours
REALIZATIONS = 100  # Section 3.2
ENERGY_U_MAX = (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)  # ours, not read off Fig. 10's axis
ORDER_U_MAX = (0.5, 1.5, math.inf)  # Fig. 11


@lru_cache(maxsize=4)
def response(name: str) -> PhaseResponse:
    if name in ("sin", "sniper"):
        return {"sin": sinusoidal, "sniper": sniper}[name]()
    return (cycle("full") if name == "hh" else reduced_cycle()).phase_response()


def _label(u_max: float) -> str:
    return "free" if math.isinf(u_max) else f"{u_max:g}"


def _table(d: dict[str, float]) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _curve(x, y, points: int = 400) -> dict:
    k = max(1, len(x) // points)
    return {"x": np.asarray(x, dtype=float)[::k].tolist(), "y": np.asarray(y, dtype=float)[::k].tolist(), "kind": "curve"}


def _smallest_step(values: list[float]) -> float:
    """Smallest rise from one value to the next: positive if the list strictly increases."""
    return float(np.min(np.diff(values)))


def chop_difference(best: OptimalStimulus, free: OptimalStimulus) -> float:
    """Distance of the constrained optimum from the unconstrained one cut at u_max, relative to its own size (L2)."""
    cut = np.clip(free.u, -best.u_max, best.u_max)
    return float(np.sqrt(np.mean((best.u - cut) ** 2) / np.mean(best.u**2)))


# ---------------------------------------------------------------- entries


def pairs(config: dict, seed: int) -> dict:
    steps = int(config["steps"])
    cycles = None if config["cycles"] == "saturation" else int(config["cycles"])
    f, out = {}, {}
    for name, case in CASES.items():
        prc = response(name)
        f[f"{name}_period"] = prc.period_ms
        limits = sorted(case["u_max"]) + [math.inf]
        runs = {m: optimal_stimulus(prc, case["beta"], m, steps=steps) for m in limits}
        free = runs[math.inf]
        for m, s in runs.items():
            key = f"{name}_{_label(m)}"
            pair = run_pair(prc, s.u, s.duration_ms, case["phi0"], cycles)
            f |= {f"{key}_calc": s.lyapunov, f"{key}_fit": pair.fitted_exponent(), f"{key}_energy": s.energy,
                  f"{key}_cycles": pair.cycles, f"{key}_roots": s.roots, f"{key}_peak": np.abs(s.u).max(),
                  f"{key}_chop": chop_difference(s, free)}
            out |= {f"u_{key}": _curve(s.times_ms, s.u), f"phi_{key}": _curve(pair.t_ms, pair.phi)}
        f[f"{name}_calc_step"] = _smallest_step([runs[m].lyapunov for m in limits[:-1]])
        f[f"{name}_energy_step"] = _smallest_step([runs[m].energy for m in limits[:-1]])
        slope = prc.evaluate(prc.omega * free.times_ms)[1]
        f[f"{name}_shape"] = np.corrcoef(free.u, slope)[0, 1]
    f["chop_simple"] = max(f[f"{n}_{_label(m)}_chop"] for n in ("sin", "sniper") for m in CASES[n]["u_max"])
    return out | {"features": _table(f)}


def fig6(config: dict, seed: int) -> dict:
    f, out = {}, {}
    for name, case in CASES.items():
        prc = response(name)
        for which, beta in zip(("low", "high"), case["large"], strict=True):
            share, sign = [], []
            for m in case["u_max"]:
                s = optimal_stimulus(prc, beta, m, steps=int(config["steps"]))
                share.append(np.mean(np.abs(s.u) >= m * (1.0 - 1e-9)))
                sign.append(np.mean(np.sign(s.u) == np.sign(prc.evaluate(s.theta)[1])))
                out[f"u_{name}_{beta:g}_{_label(m)}"] = _curve(s.times_ms, s.u)
            f |= {f"{name}_{which}_at_limit": np.mean(share), f"{name}_{which}_follows_sign": np.mean(sign)}
    return out | {"features": _table(f)}


def simulate(amplitudes: np.ndarray | None, config: dict, seed: int, order: bool, duration_ms: float) -> dict:
    """One realization. `amplitudes=None` leaves the population alone."""
    a = np.zeros(1) if amplitudes is None else amplitudes
    plant = ZimetPlant(PopulationConfig(dt_ms=float(config["dt_ms"]), noise=config["noise"]), seed,
                       max_current=max(1.0, float(np.abs(a).max())), hold_ms=HOLD_MS)
    threshold = math.inf if amplitudes is None else THRESHOLD_MV
    controller = EventTriggeredStimulus(a, signal=SignalNeed(MEAN_V, "mV"), threshold=threshold,
                                        amplitude_units=AMPLITUDE_UNITS, control_period_s=HOLD_MS / 1000.0,
                                        trigger=config["trigger"])
    pair = Adapter(controller, plant)
    pair.reset(seed)
    every = round(ORDER_EVERY_MS / HOLD_MS)
    energy, mean_v, r, unphased = 0.0, [], [], 0
    for k in range(1, round(duration_ms / HOLD_MS) + 1):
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
    prc, beta = response("rhh"), float(config["beta"])
    stimuli = {"none": None}
    limits = (*ENERGY_U_MAX, math.inf)
    f = {}
    for m in limits:
        s = optimal_stimulus(prc, beta, m, steps=int(config["steps"]))
        stimuli[_label(m)] = staircase(s.u, s.duration_ms, HOLD_MS)
        f[f"{_label(m)}_peak"] = np.abs(s.u).max()
    order = {"none", *map(_label, ORDER_U_MAX)}
    jobs = [(u, config, REALIZATIONS * seed + i, name in order, DURATION_MS, i == 0)
            for name, u in stimuli.items() for i in range(REALIZATIONS)]
    workers = int(os.environ.get("SCRUFF_WIDTH") or 1)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(_job, jobs, chunksize=5))
    else:
        done = [_job(j) for j in jobs]
    out = {}
    t_order = ORDER_EVERY_MS * np.arange(1, round(DURATION_MS / ORDER_EVERY_MS) + 1)
    for i, name in enumerate(stimuli):
        batch = done[i * REALIZATIONS:(i + 1) * REALIZATIONS]
        energy = np.array([b["energy"] for b in batch])
        f |= {f"{name}_energy": energy.mean(), f"{name}_energy_sd": energy.std(ddof=1) if len(energy) > 1 else 0.0,
              f"{name}_cycles": np.mean([b["cycles"] for b in batch])}
        v = batch[0]["mean_v"]
        out[f"mean_v_{name}"] = _curve(HOLD_MS * np.arange(1, len(v) + 1), v, 1000)
        if name in order:
            r = np.array([b["r"] for b in batch])
            f |= {f"{name}_r": np.nanmean(r), f"{name}_unphased": sum(b["unphased"] for b in batch)}
            out[f"r_{name}"] = _curve(t_order, np.nanmean(r, axis=0))
    biting = [m for m in ENERGY_U_MAX if m < f["free_peak"]]
    f["energy_step"] = _smallest_step([f[f"{_label(m)}_energy"] for m in biting])
    out["energy"] = _curve(ENERGY_U_MAX, [f[f"{_label(m)}_energy"] for m in ENERGY_U_MAX])
    return out | {"features": _table(f)}
