"""pawtrace panel entries for Moehlis, Zimet & Rajabi 2025 (`fn(config, seed) -> series`).

moehlis2025-pairs        §III and §V: the three response curves, the three inputs, phi(T), the beta sweep, synchronization
moehlis2025-population   §IV: 100 coupled, noisy neurons without control and with each input behind the event trigger (Table I)
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from adapters.pairing import Adapter
from controllers.parkinsons.baselines import NoStim
from controllers.parkinsons.moehlis2025 import EventTriggered, cycle_inputs
from plants.parkinsons.moehlis2025 import Z_SIN, Z_SNIPER, CoupledNeurons, limit_cycle, order_parameter, phase_difference

INPUTS = ("u_star", "u1", "u2")
LANES = ("off", *INPUTS)
CASES = {"sin": (10.0, 0.01), "sniper": (10.0, 0.01), "rhh": (7.0, 0.001)}  # beta, phi0 (Fig. 2-4 captions)
BETAS = np.arange(1, 11, dtype=float)                                      # the sweep (our grid)
SYNC = (-5.0, 0.5)                                                         # beta, phi0 (Fig. 8 caption)


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _curve(x, y) -> dict:
    return {"x": [float(v) for v in x], "y": [float(v) for v in y], "kind": "curve"}


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


def _rhh(config: dict):
    return limit_cycle(phase_zero=str(config.get("phase_zero", "peak")))


def _final(prc, omega: float, beta: float, phi0: float, steps: int):
    """The inputs, and phi over the cycle for each."""
    best, u = cycle_inputs(prc, omega, beta, steps=steps)
    dt = 2 * (best.t[1] - best.t[0])  # the pair takes the BVP grid's odd samples as its midpoints
    return best, u, {k: phase_difference(prc, omega, v, dt, phi0) for k, v in u.items()}


def pairs(config: dict, seed: int) -> dict:
    """§III, §V. No randomness: `seed` is unused."""
    steps = int(config.get("steps", 4000))
    cycle = _rhh(config)
    curves = {"sin": (Z_SIN, 1.0), "sniper": (Z_SNIPER, 1.0), "rhh": (cycle.prc(), cycle.omega)}
    feats, series = {"period_ms": cycle.period_ms}, {}
    for name, (beta, phi0) in CASES.items():
        prc, omega = curves[name]
        best, u, phi = _final(prc, omega, beta, phi0, steps)
        l2 = {k: float(np.sqrt(np.sum((u[k] - best.u) ** 2) * (best.t[1] - best.t[0]))) for k in ("u1", "u2")}
        feats |= {f"{name}_roots": best.roots, f"{name}_energy": best.energy,
                  f"{name}_l2_u1": l2["u1"], f"{name}_l2_u2": l2["u2"]}
        feats |= {f"{name}_phi_{k}": phi[k][-1] for k in INPUTS}
        feats[f"{name}_near_u2"] = phi["u2"][-1] / phi["u_star"][-1]
        every = max(1, steps // 200)
        for k in INPUTS:
            series[f"{name}_{k}"] = _curve(best.t[::every], u[k][::every])
        # the beta sweep: phi(T) relative to u*'s
        ratio, roots = {"u1": [], "u2": []}, []
        for b in BETAS:
            found, _, end = _final(prc, omega, b, phi0, steps)
            roots.append(found.roots)
            for k in ratio:
                ratio[k].append(end[k][-1] / end["u_star"][-1])
        for k, r in ratio.items():
            series[f"{name}_sweep_{k}"] = _curve(BETAS, r)
        series[f"{name}_sweep_roots"] = _curve(BETAS, roots)
        feats |= {f"{name}_sweep_u2_worst": min(ratio["u2"]), f"{name}_sweep_u1_low": ratio["u1"][0], f"{name}_sweep_u1_high": ratio["u1"][-1]}
        _log(f"{name}: done, {best.roots} root(s)")
    prc, omega = curves["rhh"]
    best, _, phi = _final(prc, omega, *SYNC, steps)
    feats |= {"sync_roots": best.roots} | {f"sync_phi_{k}": phi[k][-1] for k in INPUTS}
    return {"features": _table(feats), **series}


def waveforms(config: dict):
    """The three inputs for the population, one cycle each: (t in ms, {name: u in uA/cm2}, energy of one u* cycle)."""
    cycle = _rhh(config)
    best, u = cycle_inputs(cycle.prc(), cycle.omega, float(config["beta"]), rescale=bool(config.get("rescale", True)))
    return best.t, u, best.energy


def realization(config: dict, seed: int, t_ms: np.ndarray, u: dict[str, np.ndarray]) -> dict[str, tuple[float, float, int]]:
    """One noise realization, the same noise in every lane: {lane: (energy, order parameter, inputs started)}."""
    t_end = float(config.get("t_end_ms", 350.0))
    keys = ("dt_ms", "noise", "start_phase")
    out = {}
    for lane in LANES:
        plant = CoupledNeurons({k: config[k] for k in keys if k in config}, seed)
        dt = plant.params.dt_ms
        controller = NoStim(control_period_s=t_end / 1000.0) if lane == "off" else \
            EventTriggered(t_ms, u[lane], period_ms=dt, rule=config.get("trigger", "crossing"))
        pair = Adapter(controller, plant)
        pair.reset(seed)
        steps = 1 if lane == "off" else round(t_end / dt)
        stims = [pair.step().stim for _ in range(steps)]
        energy = sum(s.amplitude ** 2 for s in stims if s.on) * dt
        started = 0 if lane == "off" else controller.triggers
        lo, hi = config.get("sync_window_ms", (100.0, 300.0))
        r = order_parameter(*plant.spikes(), plant.params.n, np.arange(lo, hi, 1.0))
        out[lane] = (float(energy), float(np.nanmean(r)) if np.isfinite(r).any() else float("nan"), started)
    return out


def population(config: dict, seed: int) -> dict:
    """§IV, Table I. Realizations 1000 * seed + 0 .. 99; `SCRUFF_WIDTH` processes."""
    count = int(config.get("realizations", 100))
    t, u, cycle_energy = waveforms(config)
    seeds = [1000 * seed + i for i in range(count)]
    width = max(1, min(int(os.environ.get("SCRUFF_WIDTH", "1")), 8))
    with ProcessPoolExecutor(width) as pool:
        rows = []
        for i, row in enumerate(pool.map(realization, [config] * count, seeds, [t] * count, [u] * count)):
            rows.append(row)
            if (i + 1) % 10 == 0:
                _log(f"{i + 1}/{count} realizations")
    feats, series = {"cycle_energy": cycle_energy}, {}
    for lane in LANES:
        energy, sync, started = (np.array([r[lane][j] for r in rows], dtype=float) for j in range(3))
        feats |= {f"sync_{lane}": sync.mean(), f"sync_{lane}_sd": sync.std(ddof=1)}
        series[f"sync_each_{lane}"] = _curve(seeds, sync)
        if lane != "off":
            feats |= {f"energy_{lane}": energy.mean(), f"energy_{lane}_sd": energy.std(ddof=1), f"started_{lane}": started.mean()}
            series[f"energy_each_{lane}"] = _curve(seeds, energy)
    for lane in ("u1", "u2"):
        feats[f"energy_ratio_{lane}"] = feats[f"energy_{lane}"] / feats["energy_u_star"]
    return {"features": _table(feats), **series}
