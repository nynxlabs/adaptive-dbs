"""pawtrace panel entries for Olumuyiwa & Kumar 2025 (`fn(config, seed) -> series`).

olumuyiwa2025-fig3   no learning, no stimulation: rates, power and peak against the E-to-I weight
olumuyiwa2025-fig4   learning, no stimulation: the steady state against J_EI
olumuyiwa2025-fig5   open-loop stimulation down to the asynchronous state and back
olumuyiwa2025-fig7   the PI controller that desynchronizes
olumuyiwa2025-fig8   the two-way PI controller that holds a chosen rate

A seed draws the wiring, the weights, the starting voltages and the noise. Config: `noise`, `w_ei_start`, `trace_jump`
(params.Readings); for stimulation `spacing`, `centre`, `width_is` (params.Stimulation) and `dt_cycles`, one cycle in
the units of the controller's time constants. Threads: SCRUFF_WIDTH.

Only fig3 and fig4 have been run. The other three wait for the grid spacing, which we didn't find in the paper.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from adapters import Adapter, StimCommand, StimLimits
from controllers.parkinsons.olumuyiwa2025 import TwoWayPI
from plants.parkinsons.olumuyiwa2025 import Network, Readings, Stimulation
from plants.parkinsons.olumuyiwa2025 import analysis as a
from plants.parkinsons.olumuyiwa2025.controlled import CYCLE_S, OlumuyiwaPlant
from plants.parkinsons.olumuyiwa2025.params import DT_MS

J_GRID = tuple(range(20, 501, 20))  # mV, IV.A and IV.B
BAND_HZ = (7.0, 35.0)  # IV.A
PER_S = round(1000.0 / DT_MS)
TIMES = {"fig3_run_s": 40, "fig3_keep_s": 10,  # IV.A
         "fig4_run_s": 200, "fig4_keep_s": 20,  # 20 s is IV.B's; the run length is ours
         "start_cycles": 10,  # Figs. 7 and 8 captions; for Fig. 5, ten cycles are its 60 s
         "fig5_down_cycles": 100, "fig5_up_cycles": 100, "fig5_after_cycles": 20,  # caps, ours
         "fig7_cycles": 100, "fig8_cycles": 110, "average_cycles": 50}  # lengths ours; 50 is IV.F's


def _table(d: dict[str, float]) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _curve(x, y) -> dict:
    return {"x": np.asarray(x, dtype=float).tolist(), "y": np.asarray(y, dtype=float).tolist(), "kind": "curve"}


def _readings(config: dict) -> Readings:
    return Readings(noise=config["noise"], w_ei_start=config["w_ei_start"], trace_jump=config["trace_jump"])


def _record(net: Network, seconds: int) -> np.ndarray:
    """Spikes of `seconds` s, run one second at a time to keep the spike buffer small."""
    parts = []
    for k in range(seconds):
        spikes, _ = net.advance(PER_S)
        spikes[:, 0] += k * PER_S
        parts.append(spikes)
    return np.concatenate(parts)


def measure(spikes: np.ndarray, seconds: int) -> dict[str, float]:
    n, out = seconds * PER_S, {}
    for q in ("E", "I"):
        f, power = a.spectrum(spikes, q, n)
        out |= {f"rate_{q}": a.mean_rate(spikes, q, n), f"power_{q}": a.band_power(f, power, *BAND_HZ),
                f"peak_{q}": a.peak_hz(f, power), f"order_{q}": a.order_parameter(spikes, q, n)}
    return out


def _map(fn, items) -> list:
    """`fn` over `items` on SCRUFF_WIDTH threads; the integration releases the interpreter lock."""
    with ThreadPoolExecutor(int(os.environ.get("SCRUFF_WIDTH") or 1)) as pool:
        return list(pool.map(fn, items))


def _rank_corr(y: np.ndarray) -> float:
    """Spearman correlation of a sweep with its position."""
    r = np.argsort(np.argsort(y))
    return float(np.corrcoef(np.arange(len(y)), r)[0, 1])


# ---------------------------------------------------------------- without stimulation


def fig3(config: dict, seed: int) -> dict:
    def one(j):
        net = Network(j, _readings(config), [seed, j], plastic=False)
        net_weight = net.mean_weight_mv
        _record(net, TIMES["fig3_run_s"] - TIMES["fig3_keep_s"])
        return {"weight": net_weight} | measure(_record(net, TIMES["fig3_keep_s"]), TIMES["fig3_keep_s"])

    rows = _map(one, J_GRID)
    col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    low, high = (int(np.argmin(np.abs(col["weight"] - w))) for w in (19.97, 100.4))  # the paper's two examples
    f = {f"trend_{k}": _rank_corr(col[k]) for k in ("rate_E", "rate_I", "power_E", "power_I")}
    f |= {f"{k}_{name}": col[k][i] for name, i in (("low", low), ("high", high)) for k in rows[0]}
    return {k: _curve(col["weight"], v) for k, v in col.items() if k != "weight"} | {"features": _table(f)}


def fig4(config: dict, seed: int) -> dict:
    keep, run = TIMES["fig4_keep_s"], TIMES["fig4_run_s"]

    def one(j):
        net = Network(j, _readings(config), [seed, j])
        _record(net, run - 2 * keep)
        before = net.mean_weight_mv
        _record(net, keep)
        middle = net.mean_weight_mv
        out = measure(_record(net, keep), keep)
        return out | {"weight": net.mean_weight_mv, "drift": max(abs(net.mean_weight_mv - middle), abs(middle - before))}

    rows = _map(one, J_GRID)
    col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    j = np.array(J_GRID)
    low, high = j <= 100, j > 100
    at = {x: int(np.flatnonzero(j == x)[0]) for x in (60, 300)}
    f = {f"{k}_{x}": col[k][i] for x, i in at.items() for k in rows[0]}
    f |= {"order_I_low_max": np.max(col["order_I"][low]), "order_I_high_min": np.min(col["order_I"][high]),
          "drift_max": np.max(col["drift"])}
    f |= {f"high_minus_low_rate_{q}": col[f"rate_{q}"][high].mean() - col[f"rate_{q}"][low].mean() for q in "EI"}
    return {k: _curve(j, v) for k, v in col.items()} | {"features": _table(f)}


# ---------------------------------------------------------------- with stimulation


def _plant(config: dict, seed: int, amplitude: tuple[float, float], frequency: tuple[float, float]) -> OlumuyiwaPlant:
    stim = Stimulation(float(config["spacing"]), config["centre"], config["width_is"])
    return OlumuyiwaPlant(300.0, stim, StimLimits(frequency_hz=frequency, amplitude=amplitude, amplitude_units="mV",
                                                  on_off=True), seed, readings=_readings(config))


def fig5(config: dict, seed: int) -> dict:
    plant = _plant(config, seed, (-50.0, 50.0), (25.0, 100.0))
    amplitude, weight, rate = [], [], []

    def cycles(n: int, command: StimCommand, done=lambda w: False) -> bool:
        for _ in range(n):
            obs = plant.step(CYCLE_S, command).observation
            weight.append(obs.latest("ei_weight"))
            rate.append(obs.latest("i_rate"))
            amplitude.append(command.amplitude if command.on else 0.0)
            if done(weight[-1]):
                return True
        return False

    cycles(TIMES["start_cycles"], StimCommand(on=False))
    f = {"weight_start": weight[-1]}
    down = cycles(TIMES["fig5_down_cycles"], StimCommand(100.0, 50.0, on=True), lambda w: w < 20.0)
    f |= {"reached_20": down, "weight_down": weight[-1]}
    up = down and cycles(TIMES["fig5_up_cycles"], StimCommand(25.0, -50.0, on=True), lambda w: w > 110.0)
    f |= {"reached_110": up}
    if up:
        cycles(TIMES["fig5_after_cycles"], StimCommand(on=False))
    f |= {"stayed_up": up and weight[-1] > 110.0, "weight_end": weight[-1]}
    k = np.arange(1, len(weight) + 1)
    return {"weight": _curve(k, weight), "amplitude": _curve(k, amplitude), "rate_I": _curve(k, rate), "features": _table(f)}


def _loop(plant: OlumuyiwaPlant, controller: TwoWayPI, cycles: int, seed: int) -> dict[str, np.ndarray]:
    needed = {n.name for n in controller.needs.signals}
    adapter = Adapter(controller, plant)
    assert needed <= {s.name for s in plant.capabilities.signals}
    out: dict[str, list] = {"rate_I": [], "rate_E": [], "weight": [], "amplitude": []}
    step = plant.step

    def recorded(duration_s, command):  # keeps the signals the controller doesn't read
        r = step(duration_s, command)
        for k, name in (("rate_I", "i_rate"), ("rate_E", "e_rate"), ("weight", "ei_weight")):
            out[k].append(r.observation.latest(name))
        out["amplitude"].append(r.stim.amplitude if r.stim.on else 0.0)
        return r

    plant.step = recorded  # this instance only
    adapter.run(cycles * CYCLE_S, seed)
    return {k: np.array(v) for k, v in out.items()}


def _loop_series(run: dict[str, np.ndarray], features: dict[str, float]) -> dict:
    k = np.arange(1, len(run["rate_I"]) + 1)
    return {name: _curve(k, v) for name, v in run.items()} | {"features": _table(features)}


def fig7(config: dict, seed: int) -> dict:
    controller = TwoWayPI(target_hz=12.71, k_c=-0.05, tau_i=1.0, dt=float(config["dt_cycles"]), limits_mv=(0.0, 200.0),
                          frequencies_hz=(100.0, 100.0), control_period_s=CYCLE_S, start_cycle=TIMES["start_cycles"],
                          stop_below_mv=float(config["stop_below_mv"]))
    run = _loop(_plant(config, seed, (0.0, 200.0), (100.0, 100.0)), controller, TIMES["fig7_cycles"], seed)
    on = np.flatnonzero(run["amplitude"])
    return _loop_series(run, {"rate_I_start": run["rate_I"][:TIMES["start_cycles"]].mean(),
                              "rate_I_end": run["rate_I"][-10:].mean(), "weight_end": run["weight"][-1],
                              "stopped": controller.stopped, "amplitude_max": run["amplitude"].max(),
                              "cycles_on": len(on)})


def fig8(config: dict, seed: int) -> dict:
    controller = TwoWayPI(target_hz=23.31, k_c=-5.0, tau_i=2.7, tau_r=1.0, dt=float(config["dt_cycles"]),
                          limits_mv=(-50.0, 50.0), frequencies_hz=(125.0, 25.0), control_period_s=CYCLE_S,
                          start_cycle=TIMES["start_cycles"])
    run = _loop(_plant(config, seed, (-50.0, 50.0), (25.0, 125.0)), controller, TIMES["fig8_cycles"], seed)
    last, on = slice(-TIMES["average_cycles"], None), run["amplitude"][TIMES["start_cycles"]:]
    return _loop_series(run, {"rate_I_mean": run["rate_I"][last].mean(), "rate_I_sd": run["rate_I"][last].std(),
                              "rate_E_mean": run["rate_E"][last].mean(), "weight_mean": run["weight"][last].mean(),
                              "amplitude_mean": run["amplitude"][last].mean(), "first_amplitude": on[0],
                              "sign_changes": np.count_nonzero(np.diff(np.sign(on[on != 0])))})
