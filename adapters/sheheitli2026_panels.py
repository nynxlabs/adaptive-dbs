"""pawtrace panel entries for Sheheitli et al. 2026 (`fn(config, seed) -> series`).

sheheitli2026-cells        Fig. 1, S10 Fig: isolated cells; how many cells burst without coupling (Fig. 5 caption)
sheheitli2026-regimes      Figs. 8, 9: the two operating points
sheheitli2026-transitions  Figs. 2 to 4: the first and last example of each excitability
sheheitli2026-map          Figs. 6, 7: a coarse map over excitability and coupling
sheheitli2026-hysteresis   Fig. 10: coupling swept down and up
sheheitli2026-loop         Fig. 11, S12 Fig: the STN-GPe loop

A seed draws the network (the paper has one; we couldn't find its seed); repeats inside a run differ in their starting
voltages only, as in the paper. Config: `decay` (params.Readings); `floor_kernel`, `filter_order` (analysis.Measures);
`cell_current` for the isolated cells; `replications`, `run_s` and `keep_s`. Threads: SCRUFF_WIDTH.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import spearmanr

from plants.parkinsons.sheheitli2026 import Network, Readings, Wiring, isolated_cells
from plants.parkinsons.sheheitli2026 import analysis as a
from plants.parkinsons.sheheitli2026 import params as p

OPERATING = {"async": (-52.0, 0.050), "sync": (-56.0, 0.166)}  # Fig. 8 caption
EXAMPLES = {"64_first": (-64.0, 0.075), "64_last": (-64.0, 0.268), "58_first": (-58.0, 0.025), "58_last": (-58.0, 0.200),
            "53_first": (-53.0, 0.050), "53_last": (-53.0, 0.197)}  # Figs. 2 to 4 captions
MAP_C = (-65.0, -62.0, -60.0, -58.0, -56.0, -54.0, -52.0, -50.0)  # ours; the paper has all 16
MAP_J = tuple(round(0.025 * k, 3) for k in range(1, 15))  # ours, same ends as the paper's 28 values, which we didn't find listed
SWEEP_C = {"62": -62.0, "58": -58.0, "54": -54.0}  # Fig. 10
SWEEP_J = tuple(round(0.10 + 0.005 * k, 3) for k in range(33))  # the paper's spacing; the ends are ours
LOOP = {"async": (-52.0, 0.129), "sync": (-56.0, 0.276)}  # S12 Fig caption
DELAYS_MS = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)  # 1 ms apart is ours


def _table(d: dict[str, float]) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _curve(x, y) -> dict:
    """A frequency without a peak is drawn as 0 Hz (`np.nan_to_num` at the call)."""
    return {"x": np.asarray(x, dtype=float).tolist(), "y": np.asarray(y, dtype=float).tolist(), "kind": "curve"}


def _readings(config: dict) -> tuple[Readings, a.Measures]:
    return Readings(decay=config["decay"]), a.Measures(config["floor_kernel"], config["filter_order"])


def _map(fn, items) -> list:
    """`fn` over `items` on SCRUFF_WIDTH threads; the integration releases the interpreter lock."""
    with ThreadPoolExecutor(int(os.environ.get("SCRUFF_WIDTH") or 1)) as pool:
        return list(pool.map(fn, items))


def _measured(x, without: float, average=np.mean) -> float:
    """Average over the repeats that have an HFO peak, so an index; `without` when none has one (grey in Fig. 6)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(average(x)) if len(x) else without


def points(config: dict, seed: int, wiring: Wiring, where: list[tuple[float, float, float]], *, replications=None) -> list[dict]:
    """The paper's measures at each (c_bar, coupling, loop delay in ms), over the config's repeats."""
    readings, m = _readings(config)
    n_rep, run_s, keep_s = replications or config["replications"], config["run_s"], config["keep_s"]
    several = "top" if wiring.loop else "centroid"
    n_steps, ns = keep_s * p.STEPS_PER_S, wiring.n_stn

    def one(job):
        (c_bar, j, delay), rep = job
        net = Network(wiring, c_bar, j, [seed, rep], readings=readings, delay_ms=delay)
        net.record(run_s - keep_s)
        spikes, lfp = net.record(keep_s)
        stn = spikes[spikes[:, 1] < ns]
        isi, cell = a.intervals(stn)
        x = a.downsample(lfp)
        f, power = a.spectrum(x)
        hfo = a.hfo_peak(f, power, m, several=several)
        sta = a.triggered_envelope(stn, a.envelope(x, hfo, m), ns) if not np.isnan(hfo) else np.zeros(1)
        return {"x": x, "f": f, "power": power, "own_hfo": hfo, "isi": np.histogram(isi, np.arange(0.0, 200.01, 0.05))[0],
                "rate": a.mean_rate(stn, n_steps, ns), "cv": a.synchrony(stn, n_steps),
                "burst_pct": 100.0 * a.bursting(isi, cell, ns).mean(), "intraburst": a.intraburst_hz(isi),
                "interburst": a.interburst_hz(isi), "sta_swing": float(np.ptp(sta)),
                "gpe_rate": a.mean_rate(spikes[spikes[:, 1] >= ns], n_steps, wiring.n_gpe) if wiring.n_gpe else 0.0}

    def finish(k):
        reps = runs[k * n_rep: (k + 1) * n_rep]
        f, power = reps[0]["f"], np.mean([r["power"] for r in reps], axis=0)
        slow = a.slow_peak(f, power)
        pac = [a.coupling(r["x"], slow, r["own_hfo"], np.random.default_rng([seed, i, 1]), m) for i, r in enumerate(reps)]
        out = {q: float(np.mean([r[q] for r in reps]))  # means over repeats (Simulation protocol)
               for q in ("rate", "gpe_rate", "cv", "burst_pct", "sta_swing", "intraburst", "interburst")}
        ps = np.array([c.p for c in pac])
        return out | {"slow": slow, "hfo": a.hfo_peak(f, power, m, several=several), "beta": a.relative_beta(f, power),
                      "mi": _measured([c.index for c in pac], 0.0), "z": _measured([c.z for c in pac], 0.0),
                      "p": _measured(ps, 1.0, np.median), "with_hfo": float((~np.isnan(ps)).mean()), "significant": float((ps < 0.05).mean())}

    runs = _map(one, [(w, r) for w in where for r in range(n_rep)])
    return _map(finish, range(len(where)))


def _features(rows: dict[str, dict]) -> dict:
    return _table({f"{k}_{name}": v for name, row in rows.items() for k, v in row.items()})


# ---------------------------------------------------------------- STN alone


def cells(config: dict, seed: int) -> dict:
    readings, _ = _readings(config)
    c = np.arange(-65.0, -49.9, 0.5)
    out, f = {}, {}
    for name, loop in (("", False), ("loop_", True)):
        net = isolated_cells(c, config["cell_current"], loop=loop, readings=readings)
        net.record(config["run_s"] - config["keep_s"])
        isi, cell = a.intervals(net.record(config["keep_s"])[0])
        burst = a.bursting(isi, cell, len(c) + 1)[: len(c)]
        inside = np.array([a.intraburst_hz(isi[cell == i]) for i in range(len(c))])
        between = np.array([1000.0 / np.median(x) if len(x := isi[(cell == i) & (isi > (10.0 if burst[i] else 0.0))]) else np.nan
                            for i in range(len(c))])
        at = {q: int(np.flatnonzero(c == v)[0]) for q, v in (("65", -65.0), ("58", -58.0), ("52", -52.0))}
        f |= {f"{name}bursts_{q}": float(burst[i]) for q, i in at.items()}
        f |= {f"{name}inside_52": inside[at["52"]], f"{name}between_52": between[at["52"]],
              f"{name}onset": float(c[np.argmax(burst)]) if burst.any() else float("nan")}
        if not loop:
            i, j = np.flatnonzero(burst)[[0, -1]] if burst.any() else (0, 0)
            f |= {"inside_rise": inside[j] - inside[i], "between_fall": between[i] - between[j]}
        k = np.flatnonzero(burst)
        out |= {f"{name}inside": _curve(c[k], inside[k]), f"{name}between": _curve(c, np.nan_to_num(between))}
    wiring = Wiring(seed)
    for name, c_bar in (("64", -64.0), ("58", -58.0), ("53", -53.0)):
        net = Network(wiring, c_bar, 0.0, [seed, 0], readings=readings)
        net.record(config["run_s"] - config["keep_s"])
        isi, cell = a.intervals(net.record(config["keep_s"])[0])
        f[f"baseline_{name}"] = 100.0 * a.bursting(isi, cell, wiring.n_stn).mean()
    return out | {"features": _table(f)}


def regimes(config: dict, seed: int) -> dict:
    rows = points(config, seed, Wiring(seed), [(c, j, 0.0) for c, j in OPERATING.values()])
    return {"features": _features(dict(zip(OPERATING, rows)))}


def transitions(config: dict, seed: int) -> dict:
    rows = points(config, seed, Wiring(seed), [(c, j, 0.0) for c, j in EXAMPLES.values()])
    return {"features": _features(dict(zip(EXAMPLES, rows)))}


def coarse_map(config: dict, seed: int) -> dict:
    where = [(c, j, 0.0) for c in MAP_C for j in MAP_J]
    rows = points(config, seed, Wiring(seed), where)
    grid = {k: np.array([r[k] for r in rows]).reshape(len(MAP_C), len(MAP_J)) for k in rows[0]}
    c, sync = np.array(MAP_C), grid["cv"] > a.CV_BOUNDARY
    row = {int(-x): i for i, x in enumerate(MAP_C)}
    bursting = grid["burst_pct"] >= 15.0  # below this the paper leaves Fig. 6C and D grey

    def middle(x, where) -> float:
        x = x[where & ~np.isnan(x)]
        return float(np.median(x)) if len(x) else float("nan")

    centre = np.array([middle(grid["hfo"][i], sync[i] & bursting[i]) for i in range(len(c))])
    known = ~np.isnan(centre)
    hfo_52 = grid["hfo"][row[52]][bursting[row[52]] & ~np.isnan(grid["hfo"][row[52]])].tolist()
    fall = [grid["slow"][i][~np.isnan(grid["slow"][i])] for i in range(len(c))]
    f = {"rows_that_synchronize": float(sync.any(axis=1).sum()),
         "mi_below": middle(grid["mi"], ~sync), "mi_above": middle(grid["mi"], sync),
         "significant_share_above": float((grid["significant"][sync] == 1.0).mean()) if sync.any() else 0.0,
         "hfo_rank": _rank_corr(c[known], centre[known]),
         "hfo_65_median": centre[row[65]], "hfo_58_median": centre[row[58]],
         "hfo_52_low": min(hfo_52, default=float("nan")), "hfo_52_high": max(hfo_52, default=float("nan")),
         "slow_falls_rows": float(sum(len(x) > 1 and x[-1] < x[0] for x in fall))}
    curves = {f"{k}_{int(-x)}": _curve(MAP_J, np.nan_to_num(grid[k][i])) for i, x in enumerate(MAP_C)
              for k in ("cv", "burst_pct", "beta", "mi", "slow", "hfo")}
    return curves | {"features": _table(f)}


def _rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation; NaN when a value is missing, so that a gate on it fails."""
    if len(x) < 3 or np.isnan(x).any() or np.isnan(y).any() or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


# ---------------------------------------------------------------- hysteresis


def _jump(cv: np.ndarray) -> tuple[float, float]:
    """The two neighbouring couplings (low, high) between which synchrony changes most. `cv` follows SWEEP_J."""
    k = int(np.argmax(np.abs(np.diff(cv))))
    return SWEEP_J[k], SWEEP_J[k + 1]


def hysteresis(config: dict, seed: int) -> dict:
    """The survey pass only. The paper adds finer passes round the jumps and one with a tripled transient, so windows
    under one 0.005 step can't be seen here and settling isn't checked."""
    readings, _ = _readings(config)
    wiring, reps = Wiring(seed), range(config["replications"])

    def sweep(job):
        c_bar, rep, up = job
        grid = SWEEP_J if up else SWEEP_J[::-1]
        net = Network(wiring, c_bar, grid[0], [seed, rep], readings=readings)
        net.record(config["cold_s"])
        cv = []
        for j in grid:
            net.set_coupling(j)
            net.record(config["run_s"] - config["keep_s"])
            cv.append(a.synchrony(net.record(config["keep_s"])[0], config["keep_s"] * p.STEPS_PER_S))
        return np.array(cv if up else cv[::-1])

    jobs = [(c, r, up) for c in SWEEP_C.values() for r in reps for up in (False, True)]
    cv = dict(zip(jobs, _map(sweep, jobs)))
    f, out, printed = {}, {}, {"62": 0.18250, "54": 0.18625}  # Fig. 10 caption
    for name, c in SWEEP_C.items():
        down, up = ([_jump(cv[c, r, way]) for r in reps] for way in (False, True))
        f[f"hysteresis_{name}"] = float(all(u[0] >= d[1] for u, d in zip(up, down)))
        f |= {f"up_{name}": np.median([np.mean(u) for u in up]), f"down_{name}": np.median([np.mean(d) for d in down])}
        if name in printed:
            f[f"printed_inside_{name}"] = float(f[f"hysteresis_{name}"] and all(
                d[0] <= printed[name] <= u[1] for u, d in zip(up, down)))
        for label, way in (("down", False), ("up", True)):
            out[f"{label}_{name}"] = _curve(SWEEP_J, np.median([cv[c, r, way] for r in reps], axis=0))
    return out | {"features": _table(f)}


# ---------------------------------------------------------------- STN-GPe loop


def loop(config: dict, seed: int) -> dict:
    where = [(c, j, p.LOOP_DELAY_MS) for c, j in LOOP.values()] + [(-56.0, 0.30, d) for d in DELAYS_MS]
    wiring = Wiring(seed, loop=True)
    rows = points(config, seed, wiring, where)
    quiet = points(config, seed, wiring, [(-56.0, 0.0, p.LOOP_DELAY_MS)], replications=1)[0]
    delay = rows[len(LOOP):]
    slow, hfo = (np.array([r[k] for r in delay]) for k in ("slow", "hfo"))
    f = {f"{k}_{name}": v for name, row in zip(LOOP, rows) for k, v in row.items()}
    f |= {"beta_3ms": slow[0], "beta_10ms": slow[-1], "beta_rank": _rank_corr(np.array(DELAYS_MS), slow),
          "hfo_min": hfo.min(), "hfo_max": hfo.max(), "gpe_rate_uncoupled": quiet["gpe_rate"]}
    return {"beta_peak": _curve(DELAYS_MS, np.nan_to_num(slow)), "hfo_peak": _curve(DELAYS_MS, np.nan_to_num(hfo)),
            "features": _table(f)}
