"""pawtrace panel entries for Su et al. 2019 and Zhu et al. 2021 (`fn(config, seed) -> series`).

su_constant   beta and frequency at the targets the text prints values for, and open-loop DBS
su_dynamic    correlation with step and sine targets
su_car        the identified model: chosen order, error and correlations
zhu_rmse      open loop, P, PI and the RBF supervisor over the last 4 s

The circuit both papers use isn't wired in yet: a person still has to check our readings of that circuit's
figures. `config["plants"]` names a factory per brain state
("pd", "healthy"), e.g. {"pd": {"factory": "plants.mock.plant:MockPlant", "signal": "beta_power"}},
called as `factory(config, seed)`. A panel whose plants aren't named refuses to run.
The mock plant is for checking the wiring; its numbers mean nothing.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable

import numpy as np

from adapters.interface import SignalNeed, StimCommand
from adapters.pairing import Adapter
from adapters.scenarios import su2019 as S
from controllers.parkinsons.su2019 import FrequencyPI, car_tuning as car
from controllers.parkinsons.zhu2021.frequency import ZHU_PULSE, PositionalPI, RBFSettings, RBFSupervisor


def _plant(config: dict, state: str, seed: int):
    p = (config.get("plants") or {}).get(state)
    if not p:
        raise RuntimeError(f"no plant named for state {state!r}: this panel waits for the paper's circuit "
                           "with its beta readout (config `plants`)")
    module, name = p["factory"].split(":")
    module = importlib.import_module(module)
    settings = p.get("settings")
    if settings is not None:
        settings = getattr(module, p["settings_class"])(**settings)
    return getattr(module, name)(settings, seed), p["signal"]


def _run(config: dict, state: str, seed: int, controller: Callable, duration_s: float):
    """(t, beta, frequency), one value per controller tick; frequency is 0 while off."""
    plant, signal = _plant(config, state, seed)
    units = plant.capabilities.signal(signal).units
    trace = Adapter(controller(SignalNeed(signal, units)), plant).run(duration_s, seed)
    t = np.array([r.observation.t_end_s for r in trace.records])
    beta = np.array([r.observation.latest(signal) for r in trace.records])
    f = np.array([r.stim.frequency_hz if r.stim.on else 0.0 for r in trace.records])
    return t, beta, f


def _features(d: dict) -> dict:
    return {"features": {"x": list(d), "y": [float(v) for v in d.values()]}}


def _mean(rows: list[dict]) -> dict:
    """Mean of each number over runs; a run where a response never came makes that mean NaN."""
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def su_constant(config: dict, seed: int) -> dict:
    pulse = StimCommand(**config.get("pulse") or {})
    rows = []
    for run in range(seed, seed + config["runs"]):
        out = {}
        for state in ("healthy", "pd"):
            t, beta, _ = _run(config, state, run, lambda n: FrequencyPI(n, 0.0, start_s=1e9), S.END_S)
            out[f"{state}.beta"] = S.window_mean(t, beta)
        for name, target, f_open in (
                *((f"cl{x:g}", x, None) for x in config["targets"]),
                *((f"ol{x:g}", config["open_loop_target"], x) for x in config["open_loop_hz"])):
            gains = {} if f_open is None else {"kp": 0.0, "ki": 0.0, "f0_hz": f_open}
            t, beta, f = _run(config, "pd", run, lambda n: FrequencyPI(
                n, target, start_s=S.START_S, on_settings=pulse, **gains), S.END_S)
            out |= {f"{name}.beta": S.window_mean(t, beta), f"{name}.hz": S.window_mean(t, f),
                    f"{name}.response_s": S.response_time(t, beta, target)}
        rows.append(out)
    return _features(_mean(rows))


def su_dynamic(config: dict, seed: int) -> dict:
    pulse = StimCommand(**config.get("pulse") or {})
    rows = []
    for run in range(seed, seed + config["runs"]):
        targets = {f"step{h:g}": S.StepTargets(h, run) for h in config["holds_s"]}
        targets |= {f"sine{f:g}": S.SineTarget(f) for f in config["sines_hz"]}
        out = {}
        for name, target in targets.items():
            t, beta, _ = _run(config, "pd", run, lambda n: FrequencyPI(
                n, target, start_s=S.START_S, on_settings=pulse), S.END_S)
            out[f"{name}.r"] = S.tracking_correlation(t, beta, target)
        rows.append(out)
    return _features(_mean(rows))


def su_car(config: dict, seed: int) -> dict:
    pulse = StimCommand(**config.get("pulse") or {})
    plant, signal = _plant(config, "pd", seed)
    u, y = S.excite(plant, signal, seed, config["samples"], pulse)
    p0 = config["p0"]
    na, nb = car.best_order(y, u, config["max_order"], p0=p0)
    a, b = car.fit_rls(y, u, 3, 3, p0=p0)
    fit = car.predict_one_step(y, u, a, b)
    out = {"order.na": na, "order.nb": nb, "train.rmse": car.rmse(y[3:], fit),
           "train.r": np.corrcoef(y[3:], fit)[0, 1],
           **{f"stable.{e}": car.routh_stable(a, b, 0.80, 0.05, e)
              for e in ("beta_minus_reference", "reference_minus_beta")}}
    for i in (1, 2):
        plant, signal = _plant(config, "pd", seed + i)
        u, y = S.excite(plant, signal, seed + i, config["test_samples"], pulse)
        out[f"test{i}.r"] = np.corrcoef(y[3:], car.predict_free_run(y, u, a, b))[0, 1]
    out |= {f"a{i + 1}": v for i, v in enumerate(a)} | {f"b{i}": v for i, v in enumerate(b)}
    return _features(out)


def zhu_rmse(config: dict, seed: int) -> dict:
    y_d, start = config["target"], config["start_s"]
    pulse = StimCommand(**config["pulse"]) if "pulse" in config else ZHU_PULSE
    kw = {"start_s": start, "on_settings": pulse}
    rbf = {k: tuple(v) if isinstance(v, list) else v for k, v in config["rbf"].items()}
    build = {
        "open130": lambda n: FrequencyPI(n, y_d, kp=0.0, ki=0.0, f0_hz=130.0, **kw),
        "p": lambda n: PositionalPI(n, y_d, kp=0.1, **kw),
        "pi": lambda n: PositionalPI(n, y_d, kp=0.5, ki=0.5, integral_in=config["integral_in"], **kw),
        "rbf": lambda n: RBFSupervisor(n, y_d, kp=0.1, rbf=RBFSettings(**rbf), **kw),
    }
    rows = []
    for run in range(seed, seed + config["runs"]):
        t, beta, _ = _run(config, "healthy", run, lambda n: FrequencyPI(n, 0.0, start_s=1e9),
                          config["duration_s"])
        out = {"healthy.beta": S.window_mean(t, beta, start, t[-1])}
        for name, make in build.items():
            t, beta, _ = _run(config, "pd", run, make, config["duration_s"])
            out[f"{name}.rmse"] = S.rmse_last(t, beta, y_d)
        rows.append(out)
    return _features(_mean(rows))
