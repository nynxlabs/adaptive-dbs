"""pawtrace panel entries for Dovzhenok, Park, Worth & Rubchinsky 2013 (`fn(config, seed) -> series`).

dovzhenok-setups     the ten electrode arrangements: how much of the STN each one stimulates (no simulation)
dovzhenok-fig4       delayed feedback on the strongly synchronous and on the intermittent network (Fig. 4)
dovzhenok-gsyn       the same feedback from one regime to the other, at rising strength (Fig. 5's question)
dovzhenok-electrodes the two regimes of Fig. 4 under all ten arrangements (Figs. 5 and 6's question)

Only the first has been run. The last three need a whole set of cell and synapse parameters, which we don't have
yet: set `config["params"]` to "module:function" returning a `NetworkParams`; without it they stop with
`MissingParameters`. Made-up parameters are refused unless the config says `wiring_only`.

Synchrony is the paper's: the number of principal components that capture 80% of the variation of the ten
STN cells' r (Methods). Fewer means more synchronous. Its change is stimulated minus unstimulated, both from
the same starting state. The model has no noise, so `seed` sets that starting state and nothing else.
"""
from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from controllers.parkinsons.dovzhenok2013 import DelayedFeedback
from plants.parkinsons.dovzhenok2013 import SITES, ElectrodeArray, Electrodes, Network, NetworkParams
from plants.parkinsons.dovzhenok2013.model import R, V
from plants.parkinsons.dovzhenok2013.toy import SOURCE as TOY

# Fig. 4's caption: w1 = 0.3, w2 = 0, I_app = 5; A) g_syn = 1.3, K_f = 45; B) g_syn = 0.9, K_f = 35
STRONG, INTERMITTENT = {"g_syn": 1.3, "K_f": 45.0}, {"g_syn": 0.9, "K_f": 35.0}


class MissingParameters(ValueError):
    """No usable parameter set was given."""


@dataclass(frozen=True)
class Condition:
    """One lane. `K_f = 0` is the unstimulated network."""

    g_syn: float
    K_f: float
    sites: tuple[int, ...] = SITES["two_apart"]
    w1: float = 0.3
    w2: float = 0.0


def load_params(config: dict) -> NetworkParams:
    where = config.get("params")
    if not where:
        raise MissingParameters("the network has no parameter set here yet: set config params "
                                "to 'module:function' returning a NetworkParams")
    module, name = str(where).split(":")
    p = getattr(importlib.import_module(module), name)()
    if p.source == TOY and not config.get("wiring_only"):
        raise MissingParameters("toy parameters model nothing: only a wiring_only config may use them")
    return p


def simulate(config: dict, conditions: Sequence[Condition], seed: int, *, on_ms: float, record_ms: tuple[float, float]) -> dict:
    """Run every condition side by side from one starting state. Returns {"r": (samples, lanes, cells) over
    `record_ms`, "v": the same for V from the start, "stim": the largest |I_stim| of each lane}."""
    dt, every = float(config["dt_ms"]), round(float(config["sample_ms"]) / float(config["dt_ms"]))
    g = np.array([[c.g_syn] for c in conditions])
    net = Network(load_params(config).at(g, float(config["I_app"])), seed, v0_range=tuple(config["v0_mV"]), dt_ms=dt,
                  lanes=len(conditions))
    array = ElectrodeArray([Electrodes(tuple(c.sites), c.w1, c.w2) for c in conditions])
    loop = DelayedFeedback(period_ms=float(config["T_ms"]), tau_s_ms=float(config["tau_s_ms"]), C1=float(config["C1"]),
                           K_f=np.array([[c.K_f] for c in conditions]), dt_ms=dt)
    on, (start, stop) = round(on_ms / dt), (round(x / dt) for x in record_ms)
    r, v, peak = [], [], np.zeros(len(conditions))
    for k in range(stop):
        if k % every == 0:
            v.append(net.stn[V].copy())
            if k >= start:
                r.append(net.stn[R].copy())
        # the filter runs from t = 0, so its delays are full when the current is switched on
        now = array.spread(loop.current(0.0)) if k >= on else 0.0
        loop.observe(array.lfp(net.i_syn_stn(), now))
        I_stim = array.spread(loop.current(0.5)) if k >= on else 0.0
        if k >= on:
            peak = np.maximum(peak, np.abs(I_stim).max(-1))
        net.step(I_stim)
    if not np.isfinite(net.stn).all():
        raise FloatingPointError("the network blew up: the step is too long for these parameters")
    return {"r": np.array(r), "v": np.array(v), "stim": peak}


def n_components(x: np.ndarray, fraction: float, *, scaled: bool) -> float:
    """Principal components needed for `fraction` of the variation of x (samples, cells). `scaled` divides
    each cell by its standard deviation first. NaN if nothing varies."""
    x = x - x.mean(0)
    if scaled:
        sd = x.std(0)
        if np.any(sd == 0):
            return float("nan")
        x = x / sd
    var = np.linalg.svd(x, compute_uv=False) ** 2
    if var.sum() == 0:
        return float("nan")
    return float(np.searchsorted(np.cumsum(var) / var.sum(), fraction - 1e-12) + 1)


def burst_period(r: np.ndarray, sample_ms: float) -> float:
    """Period (ms) of the largest peak in the cells' summed spectrum of r (samples, cells); NaN if flat."""
    x = (r - r.mean(0)) * np.hanning(len(r))[:, None]
    n = 8 * len(r)  # padded, so a 5 s window doesn't round the period
    p = (np.abs(np.fft.rfft(x, n, axis=0)) ** 2).sum(1)
    low = int(np.ceil(n * sample_ms / 1000.0))  # leave out drifts slower than 1 Hz
    k = low + int(np.argmax(p[low:]))
    return float(n * sample_ms / k) if p[k] > 0 else float("nan")


def _components(config: dict, r: np.ndarray) -> np.ndarray:
    return np.array([n_components(r[:, i], float(config["pc_fraction"]), scaled=bool(config["pc_scaled"]))
                     for i in range(r.shape[1])])


def _table(d: dict[str, float]) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _curve(x, y) -> dict:
    return {"x": np.asarray(x, dtype=float).tolist(), "y": np.asarray(y, dtype=float).tolist(), "kind": "curve"}


def setups(config: dict, seed: int) -> dict:
    """The stimulated share of the STN (%) for each arrangement and w2, and the feedback's delay tau."""
    w1 = float(config["w1"])
    f = {f"{name}_w2_{w2:g}": 100.0 * Electrodes(sites, w1, w2).stimulated_fraction
         for name, sites in SITES.items() for w2 in config["w2"]}
    f["tau_ms"] = float(config["T_ms"]) / 2.0
    return {"features": _table(f)}


def fig4(config: dict, seed: int) -> dict:
    """Fig. 4: both regimes, off and on."""
    lanes = [Condition(**c) for c in (STRONG | {"K_f": 0.0}, STRONG, INTERMITTENT | {"K_f": 0.0}, INTERMITTENT)]
    on, wait, keep = float(config["on_ms"]), float(config["settle_ms"]), float(config["record_ms"])
    out = simulate(config, lanes, seed, on_ms=on, record_ms=(on + wait, on + wait + keep))
    pc, dt = _components(config, out["r"]), float(config["sample_ms"])
    f = {"pc_strong_off": pc[0], "pc_strong_on": pc[1], "pc_intermittent_off": pc[2], "pc_intermittent_on": pc[3],
         "change_strong": pc[1] - pc[0], "change_intermittent": pc[3] - pc[2],
         "period_strong_off": burst_period(out["r"][:, 0], dt), "period_intermittent_off": burst_period(out["r"][:, 2], dt),
         "stim_peak_strong": out["stim"][1], "stim_peak_intermittent": out["stim"][3]}
    t = np.arange(len(out["v"])) * dt
    show = (t >= on - 1000.0) & (t < on + 2000.0)
    traces = {f"v{cell}_{name}": _curve(t[show], out["v"][show, lane, cell - 1])
              for name, lane in (("strong", 1), ("intermittent", 3)) for cell in (5, 7)}
    return traces | {"features": _table(f)}


def gsyn(config: dict, seed: int) -> dict:
    """The change in components against g_syn and K_f, with Fig. 4's electrodes."""
    gs, ks = [float(g) for g in config["g_syn"]], [float(k) for k in config["K_f"]]
    lanes = [Condition(g, k) for g in gs for k in (0.0, *ks)]
    on = float(config["on_ms"])
    out = simulate(config, lanes, seed, on_ms=on, record_ms=(on + float(config["settle_ms"]),
                                                            on + float(config["settle_ms"]) + float(config["record_ms"])))
    pc = _components(config, out["r"]).reshape(len(gs), len(ks) + 1)
    change = pc[:, 1:] - pc[:, :1]
    strongest = change[:, -int(config["strongest"]):].mean(1)
    f = {f"pc_off_{g:g}": v for g, v in zip(gs, pc[:, 0])}
    f |= {f"max_change_{g:g}": max(v, 0.0) for g, v in zip(gs, change.max(1))}  # 0 at zero strength, as in Fig. 7
    f |= {f"min_change_{g:g}": v for g, v in zip(gs, change.min(1))}
    return {f"change_{g:g}": _curve(ks, change[i]) for i, g in enumerate(gs)} | {
        "strongest": _curve(gs, strongest), "g_syn": _curve(gs, gs), "features": _table(f)}


def electrodes(config: dict, seed: int) -> dict:
    """Both regimes of Fig. 4 under the ten arrangements."""
    kinds = [(name, float(w2)) for name in SITES for w2 in config["w2"]]
    regimes = {"strong": STRONG, "intermittent": INTERMITTENT}
    lanes = [Condition(**(c | {"K_f": 0.0})) for c in regimes.values()]
    lanes += [Condition(**c, sites=SITES[name], w2=w2) for c in regimes.values() for name, w2 in kinds]
    on = float(config["on_ms"])
    out = simulate(config, lanes, seed, on_ms=on, record_ms=(on + float(config["settle_ms"]),
                                                            on + float(config["settle_ms"]) + float(config["record_ms"])))
    pc = _components(config, out["r"])
    change = pc[2:].reshape(2, len(kinds)) - pc[:2, None]
    labels = [f"{name}_w2_{w2:g}" for name, w2 in kinds]
    f = {}
    for i, regime in enumerate(regimes):
        f |= {f"{regime}_less_synchronous": float(np.sum(change[i] > 0)), f"{regime}_more_synchronous": float(np.sum(change[i] < 0))}
    return {regime: _table(dict(zip(labels, change[i]))) for i, regime in enumerate(regimes)} | {"features": _table(f)}
