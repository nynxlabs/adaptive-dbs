"""pawtrace panel entries for Chen et al. 2026 (`fn(config, seed) -> series`).

chen_constant   open-loop 130 Hz, PI and fuzzy adaptive PI at a beta target of 110 (Table 3)
chen_steps      PI and fuzzy adaptive PI at the stepped target (Table 4)

`config["circuit"]` names the plant: {"factory": "module:Class", "settings": {...}, "signal": name}.
`config["cleared"]` holds one dated note for each setting in `TO_SETTLE`, once it's settled. Until all are there, every
panel refuses to run on anything but the mock plant, which only checks the wiring: its numbers mean nothing.

We didn't find how the paper scales beta power, but it defines its target, 110, as the beta power under
open-loop DBS at 130 Hz. So `beta_scale` runs that condition first, on seeds of its own, and multiplies the
plant's signal to give 110 there. The paper gives its values in dB; taking them as proportional to power is
our reading.
"""
from __future__ import annotations

import importlib
import re

import numpy as np

from adapters.interface import SignalNeed, StimCommand
from adapters.pairing import Adapter
from adapters.scenarios import chen2026 as S
from controllers.parkinsons.chen2026 import FuzzyAdaptivePI, FuzzyGains, IncrementalPI, MembershipSets

MOCK = "plants.mock.plant:MockPlant"
TO_SETTLE = ("circuit", "output_sign", "fuzzy_sets")   # before the first run


def _circuit(config: dict, seed: int):
    c = config["circuit"]
    if c["factory"] != MOCK:
        cleared = config.get("cleared") or {}
        waiting = [d for d in TO_SETTLE if not re.search(r"\b20\d\d-\d\d-\d\d\b", str(cleared.get(d)))]
        if waiting:
            raise RuntimeError("this panel waits for open settings: config `cleared` needs a dated "
                               f"note for {', '.join(waiting)}")
    module, name = c["factory"].split(":")
    module, settings = importlib.import_module(module), c["settings"]
    if c["factory"] == MOCK:
        settings = module.MockConfig(**settings)
    return getattr(module, name)(settings, seed)


def _run(config: dict, seed: int, name: str, target, scale: float):
    """One 30 s run: (t, beta in the paper's units, pulse times), one beta value per update."""
    plant, signal = _circuit(config, seed), config["circuit"]["signal"]
    need = SignalNeed(signal, plant.capabilities.signal(signal).units)
    kw = {"output_sign": config["output_sign"], "update_period_s": config["update_period_s"],
          "beta_scale": scale, "start_s": S.START_S, "on_settings": StimCommand(**config["pulse"])}
    if name == "ol130":
        ctl = IncrementalPI(need, target, kp=0.0, ki=0.0, f0_hz=S.OPEN_LOOP_HZ, **kw)
    elif name == "pi":
        ctl = IncrementalPI(need, target, **kw)
    else:
        f = config["fuzzy"]
        gains = FuzzyGains(_sets(f["inputs"]), _sets(f["outputs"]), f["error_range"], f["rate_range"],
                           f["kp_factor"], f["ki_factor"], f["defuzzify"])
        ctl = FuzzyAdaptivePI(need, target, fuzzy=gains, gain_update=f["gain_update"],
                              fuzzy_sign=f["fuzzy_sign"], **kw)
    trace = Adapter(ctl, plant).run(S.END_S, seed)
    t = np.array([r.observation.t_end_s for r in trace.records])
    beta = scale * np.array([r.observation.latest(signal) for r in trace.records])
    return t, beta, trace.pulses().times_s


def _sets(points: dict) -> MembershipSets:
    if points.get("even"):
        return MembershipSets.even(points["limit"])
    return MembershipSets(points["limit"], tuple(points["nb"]),
                          tuple(tuple(t) for t in points["triangles"]), tuple(points["pb"]))


def _constant(t_s: float) -> float:
    return S.TARGET


def beta_scale(config: dict) -> float:
    """110 over the plant's mean signal under open-loop 130 Hz DBS, on the calibration seeds."""
    if not config["calibration_seeds"]:
        raise ValueError("calibration_seeds is empty")
    raw = []
    for seed in config["calibration_seeds"]:
        t, beta, _ = _run(config, seed, "ol130", _constant, 1.0)
        raw.append(S.mean_beta(t, beta))
    return S.TARGET / float(np.mean(raw))


def _panel(config: dict, seed: int, names: tuple[str, ...], target) -> dict:
    seeds = range(seed, seed + config["runs"])
    if set(seeds) & set(config["calibration_seeds"]):
        raise ValueError("calibration seeds may not be scored")
    scale = beta_scale(config)
    out = {"beta_scale": scale}
    for name in names:
        rows = []
        for run in seeds:
            t, beta, pulses = _run(config, run, name, target, scale)
            rows.append((S.mean_frequency(pulses), S.mean_beta(t, beta), S.relative_error(t, beta, target)))
        rows = np.array(rows)
        for i, what in enumerate(("hz", "beta", "error")):
            out[f"{name}.{what}"] = rows[:, i].mean()
            out[f"{name}.{what}.sd"] = rows[:, i].std(ddof=1) if len(rows) > 1 else 0.0
    return {"features": {"x": list(out), "y": [float(v) for v in out.values()]}}


def chen_constant(config: dict, seed: int) -> dict:
    return _panel(config, seed, ("ol130", "pi", "fapi"), _constant)


def chen_steps(config: dict, seed: int) -> dict:
    return _panel(config, seed, ("pi", "fapi"), S.step_target)
