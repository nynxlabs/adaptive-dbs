"""pawtrace panel entries for Rosenblum 2020 (`fn(config, seed) -> series`).

rosenblum2020-bvp       Bonhoeffer-van der Pol ensemble: unforced rhythm, Fig. 4 (fixed settings), Fig. 6 (self-tuned)
rosenblum2020-charge    Fig. 10: nine pulse shapes on the same ensemble
rosenblum2020-rossler   Roessler ensemble: onset of the rhythm, Figs. 7 and 8a, strong coupling

pawtrace seed s runs realizations 100 s, 100 s + 1, ...; every case of a realization shares its oscillators and start.
Config: `gap` ("end": the pause runs from one pulse's end to the next one's start; "onset": start to start),
`halvings` (the integrator's step is halved this many times), and for the charge panel `psi_sign` and `balance`
("longer": the balancing pulse keeps a tenth of the strength and lasts longer for more narrow pulses; "stronger": it
keeps its length). RL_DBS_WORKERS sets how many processes run at once (default 1).
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from adapters.interface import SignalNeed, StimCommand
from adapters.pairing import IncompatiblePairError, check_pair
from controllers.parkinsons.rosenblum2020 import (
    Adaptation,
    VulnerablePhaseConfig,
    VulnerablePhaseController,
    charge_balanced,
    rectangular,
)
from plants.parkinsons.rosenblum2020 import MEAN_X, MEAN_Y, UNITS, EnsembleConfig, RosenblumPlant

# One model time unit is 1 s in the interface. START_S is the paper's, for Figs. 4 and 6. The rest are our choices.
START_S = 1000.0
END_S = 10_000.0
WINDOW_S = 2000.0  # the last stretch, for S and the settled theta0 and eps
BASELINE_S = 500.0  # before the start, for a_stop
REALIZATIONS = {"bvp": 10, "charge": 10, "rossler": 5}

PI = math.pi
PULSE_S = 0.2  # delta
BVP_OMEGA0 = 2 * PI / 32.5
MU = 500.0
DETUNE = (0.85, 0.925, 1.0, 1.075, 1.15)  # the range of Fig. 8a's caption, +-15%; the grid is ours
PERIOD_S = {"bvp": 0.05, "rossler": 0.02}  # control period = plant step


# ---------------------------------------------------------------- one run


def _bvp_job(**changes) -> dict:
    """Section III's self-tuned settings for the Bonhoeffer-van der Pol ensemble."""
    return {"model": "bvp", "psi": -PI / 4, "coupling": 0.03, "omega0": BVP_OMEGA0, "tolerance": 0.08 * PI, "a_max": 0.2,
            "gap_s": 1.0, "theta0": 0.0, "eps": 0.0, "k": (0.025, 500.0, 0.01, 5.0), "shape": None,
            "both_sides": True} | changes


def _rossler_job(**changes) -> dict:
    """Section III.A's settings for the Roessler ensemble."""
    return {"model": "rossler", "psi": PI / 4, "coupling": 0.1, "omega0": 1.0, "tolerance": 0.04 * PI, "a_max": 2.0,
            "gap_s": 0.4, "theta0": 0.0, "eps": -0.5, "k": (0.001, 500.0, 0.001, 5.0), "shape": None,
            "both_sides": True} | changes


def _controller(job: dict, period: float) -> VulnerablePhaseController:
    gap = job["gap_s"] if job["gap"] == "end" else max(0.0, job["gap_s"] - PULSE_S)
    if job["shape"] is None:
        shape = rectangular(PULSE_S, gap, period)
    else:
        shape = charge_balanced(PULSE_S, gap, period, **job["shape"])
    adapt = None if job["k"] is None else Adaptation(*job["k"], stop_fraction=0.2, baseline_s=BASELINE_S)
    config = VulnerablePhaseConfig(omega0=job["omega0"], alpha=0.3 * job["omega0"], mu=MU, theta0=job["theta0"],
                                   eps=job["eps"], tolerance=job["tolerance"], a_max=job["a_max"], start_s=START_S,
                                   adapt=adapt, both_sides=job["both_sides"])
    return VulnerablePhaseController(config, shape, signal=SignalNeed(MEAN_X, UNITS), amplitude_units=UNITS,
                                     control_period_s=period)


def _plant(job: dict, seed: int) -> RosenblumPlant:
    make = EnsembleConfig.bvp if job["model"] == "bvp" else EnsembleConfig.rossler
    hold = 2 ** job["halvings"]
    size = {"n": job["n"]} if job.get("n") else {}
    config = make(psi=job["psi"], coupling=job["coupling"], dt=PERIOD_S[job["model"]] / hold, **size)
    return RosenblumPlant(config, seed, max_amplitude=job.get("a_max", 1.0), hold_steps=hold)


def _free(job: dict, seed: int) -> np.ndarray:
    """Rows (X, Y) of the same ensemble without stimulation, from t = 0 on."""
    plant = _plant(job, seed)
    o = plant.step(END_S, StimCommand(amplitude=0.0, on=False)).observation
    return np.column_stack([o.values[MEAN_X], o.values[MEAN_Y]])


def _stimulated(job: dict, seed: int) -> tuple[np.ndarray, VulnerablePhaseController]:
    """X under the controller, which is handed `mean_x` and nothing else. Cut short if the ensemble diverges."""
    period = PERIOD_S[job["model"]]
    plant, controller = _plant(job, seed), _controller(job, period)
    if problems := check_pair(controller.needs, plant.capabilities):
        raise IncompatiblePairError("VulnerablePhaseController", "RosenblumPlant", problems)
    observation, x = plant.reset(seed), np.empty(round(END_S / period))
    for i in range(len(x)):
        try:
            observation = plant.step(period, controller.act(observation)).observation
        except FloatingPointError:
            return x[:i], controller
        x[i] = observation.values[MEAN_X][-1]
    return x, controller


def _frequency(x: np.ndarray, period: float) -> float:
    """rad/s, from the first to the last upward crossing of the mean, a quarter of the standard deviation of hysteresis."""
    z, low, crossings = (x - x.mean()) / x.std(), False, []
    for i, v in enumerate(z):
        if v < -0.25:
            low = True
        elif low and v > 0.25:
            low = False
            crossings.append(i)
    if len(crossings) < 2:
        return math.nan
    return 2 * PI * (len(crossings) - 1) / ((crossings[-1] - crossings[0]) * period)


def bunches(fired: list[tuple[float, int, float]], after_s: float, apart_s: float) -> list[int]:
    """Stimuli per bunch: a run on one side with less than `apart_s` between them. The last one may be cut short."""
    out, last = [], None
    for t, side, _ in fired:
        if t < after_s:
            continue
        if last and side == last[1] and t - last[0] < apart_s:
            out[-1] += 1
        else:
            out.append(1)
        last = (t, side)
    return out[:-1]


def simulate(job: dict) -> dict:
    """One case of one realization. S needs the unforced twin: the same oscillators and start, the same window."""
    period = PERIOD_S[job["model"]]
    tail = round(WINDOW_S / period)
    if "a_max" not in job:
        xy = _free(job, job["seed"])[-tail:]
        return {"std": xy[:, 0].std(), "x": xy[:, 0].mean(), "y": xy[:, 1].mean(), "omega": _frequency(xy[:, 0], period)}
    free = _free(job, job["seed"])[:, 0]
    if "detune" in job:
        job = job | {"omega0": job["detune"] * _frequency(free[-tail:], period)}
    x, c = _stimulated(job, job["seed"])
    diverged = len(x) < len(free)  # then the pulses blew the ensemble up: S counts as 0
    before = x[round((START_S - BASELINE_S) / period):round(START_S / period)]
    sizes = bunches(c.fired, END_S - WINDOW_S, PI / 2 / job["omega0"])
    out = {"S": 0.0 if diverged else free[-tail:].std() / x[-tail:].std(),
           "S_before": 0.0 if diverged else before.std() / x[-tail:].std(), "diverged": float(diverged),
           "theta0": c.theta0, "eps": c.eps, "bunch": float(np.median(sizes)) if sizes else 0.0,
           "pulse": float(np.mean([abs(f[2]) for f in c.fired[-100:]])) if c.fired else 0.0}
    if job.get("keep"):
        every = max(1, len(x) // 2500)
        u = np.array(c.updates).reshape(-1, 4)
        out["curves"] = {"x": (np.arange(1, len(x) + 1)[::every] * period, x[::every]),
                         "theta0": (u[:, 0], u[:, 1]), "eps": (u[:, 0], u[:, 2])}
    return out


# ---------------------------------------------------------------- summaries


def _circular_mean(angles: list[float]) -> float:
    z = np.exp(1j * np.asarray(angles)).mean()
    return float(np.angle(z) % (2 * PI))


def _series(cases: dict[str, dict], panel: str, config: dict, seed: int) -> dict:
    """Median over realizations of every number, `<case>_<number>` (theta0: circular mean; diverged: share), and S's spread."""
    seeds = [100 * seed + i for i in range(REALIZATIONS[panel])]
    settings = {"gap": config["gap"], "halvings": int(config["halvings"])}
    keys = [(name, s) for name in cases for s in seeds]
    jobs = [cases[name] | settings | {"seed": s, "keep": s == seeds[0]} for name, s in keys]
    workers = int(os.environ.get("RL_DBS_WORKERS", "1"))
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(simulate, jobs))
    else:
        results = [simulate(j) for j in jobs]
    table, out = {}, {}
    for name in cases:
        rows = [r for (n, _), r in zip(keys, results, strict=True) if n == name]
        for label, (t, v) in rows[0].pop("curves", {}).items():
            out[f"{label}_{name}"] = {"x": np.round(t, 2).tolist(), "y": np.round(v, 5).tolist(), "kind": "curve"}
        for number in rows[0]:
            values = [r[number] for r in rows]
            summary = {"theta0": _circular_mean, "diverged": np.mean}.get(number, np.median)
            table[f"{name}_{number}"] = float(summary(values))
        if "S" in rows[0]:
            table |= {f"{name}_S_min": min(r["S"] for r in rows), f"{name}_S_max": max(r["S"] for r in rows)}
    return out | {"features": {"x": list(table), "y": [float(v) for v in table.values()], "kind": "table"}}


def _put(out: dict, **numbers: float) -> dict:
    for k, v in numbers.items():
        out["features"]["x"].append(k)
        out["features"]["y"].append(float(v))
    return out


def _table(out: dict) -> dict[str, float]:
    return dict(zip(out["features"]["x"], out["features"]["y"], strict=True))


# ---------------------------------------------------------------- entries


def bvp(config: dict, seed: int) -> dict:
    out = _series({
        "free": {"model": "bvp", "psi": 0.0, "coupling": 0.03},
        "uncoupled": {"model": "bvp", "psi": 0.0, "coupling": 0.0},  # note 17: the way to the fixed point
        "fixed": _bvp_job(psi=0.0, eps=-0.05, k=None),
        "minus": _bvp_job(psi=-PI / 4),
        "plus": _bvp_job(psi=PI / 4),
    }, "bvp", config, seed)
    return _put(out, free_period=2 * PI / _table(out)["free_omega"])


def charge(config: dict, seed: int) -> dict:
    def balanced(delay: float, pulses: int = 1, **more) -> dict:
        lasts = 10 * PULSE_S * (pulses if config["balance"] == "longer" else 1)
        return {"tolerance": 0.02 * PI, "gap_s": 0.2,
                "shape": {"delay_s": delay, "balance_s": lasts, "pulses": pulses}} | more

    if config["balance"] not in ("longer", "stronger"):
        raise ValueError(f"unknown balance {config['balance']!r}")
    if config["gap"] != "end":
        raise ValueError("the pulse shapes need gap 'end': start to start, neighbouring narrow pulses would merge")
    cases = {"1": {"tolerance": 0.08 * PI}, "2": {"tolerance": 0.04 * PI}, "3": {"tolerance": 0.02 * PI},
             "4": balanced(0.0), "5": balanced(2.0), "6": balanced(6.0),
             "7": balanced(6.0, 2), "8": balanced(6.0, 3), "9": balanced(6.0, 3, both_sides=False)}
    psi = math.copysign(PI / 4, config["psi_sign"])
    return _series({f"case{k}": _bvp_job(psi=psi, **c) for k, c in cases.items()}, "charge", config, seed)


def rossler(config: dict, seed: int) -> dict:
    strong = {"coupling": 0.2}
    k4_low = (0.001, 500.0, 0.001, 0.5)
    out = _series({
        "below": {"model": "rossler", "psi": 0.0, "coupling": 0.03},
        "above": {"model": "rossler", "psi": 0.0, "coupling": 0.1},
        "fig7": _rossler_job(),
        **{f"detune{f:g}": _rossler_job(detune=f) for f in DETUNE},
        "strong_a2": _rossler_job(**strong),
        "strong_a4": _rossler_job(**strong, a_max=4.0),
        "strong_k4": _rossler_job(**strong, a_max=4.0, k=k4_low),
        "strong_eps1": _rossler_job(**strong, a_max=4.0, eps=-1.0),
    }, "rossler", config, seed)
    f = _table(out)
    return _put(out, detune_worst=min(f[f"detune{d:g}_S"] for d in DETUNE), onset=f["below_std"] / f["above_std"])
