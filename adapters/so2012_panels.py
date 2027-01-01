"""pawtrace panel entries for So, Kent & Grill 2012 (`fn(config, seed) -> series`).

cells       unconnected cells: spontaneous rate, f-I curves (§3.1, Fig. 2-5)
network     healthy, PD, and PD with 130 Hz STN DBS: firing rates and error index (Fig. 6, Table 5)
frequency   error index against STN DBS frequency (Fig. 7C)
stn_dbs     the two monkeys' STN activation profiles (Fig. 8)
gpi_dbs     the four contacts at two voltages (Fig. 10)
grid        local cells against passing fibers, stimulated or silenced (Fig. 9, 11, 12, 13)

Each condition runs `n_sims` simulations of `run_s` seconds, 20 and 10 in the paper (§2.2). Simulation
j has the same start, sensorimotor input and choice of cells in every condition, so conditions are
compared pairwise.

The error index is errors over inputs, per cell. Every run also reports `ei_runs`, where stray spikes
between two windows count once, and the three error types apart. Our checks use `ei`, where each stray
spike counts: that's our choice. Only `cells` and `network` have been run so far.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from adapters.interface import StimCommand
from plants.parkinsons.so2012 import SoPlant, single_cell
from plants.parkinsons.so2012.controlled import count_errors
from plants.parkinsons.so2012.params import DBS, WINDOW_MS

PLANT_KEYS = ("n_cells", "dt_ms", "bias", "kick", "wiring", "th_k_fourth", "smc_draw", "lead_in_ms")
RUN_KEYS = ("stage", "n_sims", "run_s", "workers", "freqs_hz", "target", "mode", "levels")
RATE_POPS = ("stn", "gpe", "gpi", "th")

# Fig. 8 caption: share of STN cells and of GPi fibers activated, for each monkey
MONKEYS = {"R7160_ineffective": (0.28, 0.10), "R7160_effective": (0.38, 0.16),
           "R370_ineffective": (0.32, 0.66), "R370_effective": (0.48, 0.82)}
# Fig. 10 caption: share of GPi cells and of GPe fibers activated, for each contact and voltage
CONTACTS = {"C0_2V": (0.42, 0.12), "C1_2V": (0.66, 0.28), "C2_2V": (0.48, 0.34), "C3_2V": (0.16, 0.20),
            "C0_5V": (0.72, 0.40), "C1_5V": (0.92, 0.58), "C2_5V": (0.90, 0.68), "C3_5V": (0.60, 0.50)}
# §2.3: the local cells of each target and the fibers passing it
FIBERS = {"stn": "gpi", "gpi": "gpe"}


def simulate(config: dict, seed: int, *, state: str = "pd", targets: dict | None = None, lesion: dict | None = None,
             freq_hz: float = DBS["freq_hz"], amplitude: float = DBS["amp"]) -> dict:
    """One simulation of `run_s` seconds. Stimulation, if any, and lesions last the whole run."""
    if unknown := set(config) - {*PLANT_KEYS, *RUN_KEYS}:
        raise ValueError(f"unknown config keys {sorted(unknown)}")
    plant = SoPlant({**{k: config[k] for k in PLANT_KEYS if k in config}, "state": state, "targets": targets or {},
                     "lesion": lesion or {}, "step_ms": 500.0}, seed)
    plant.reset()
    ms = 1000.0 * float(config["run_s"])
    plant.step(ms / 1000.0, StimCommand(on=bool(targets), frequency_hz=freq_hz, amplitude=amplitude))
    spikes = {p: tuple(np.concatenate([s[p][j] for s in plant.spikes]) for j in (0, 1)) for p in RATE_POPS}
    n = plant.config["n_cells"]
    on = plant.onsets()
    e = count_errors(spikes["th"], on, n, 0.0, ms)
    late = on > ms - WINDOW_MS                              # windows the run cuts off are not scored
    cut = count_errors(spikes["th"], on[late], n, ms, ms)
    inputs = (e["inputs"] - cut["inputs"]) * n
    miss, burst = e["miss"] - cut["miss"], e["burst"] - cut["burst"]
    row = {f"{p}_rate": len(spikes[p][0]) / n / (ms / 1000.0) for p in RATE_POPS}
    return row | {"ei": (miss + burst + e["spurious"]) / inputs, "ei_runs": (miss + burst + e["spurious_runs"]) / inputs,
                  "miss": miss / inputs, "burst": burst / inputs, "spurious": e["spurious"] / inputs}


def _progress(done: int, total: int) -> None:
    """"done/total" to scruff's progress file, if this runs under scruff."""
    if path := os.environ.get("SCRUFF_PROGRESS"):
        Path(path).write_text(f"{done}/{total}\n")


def sim_seeds(seed: int, n: int) -> list[int]:
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([2012, seed]).spawn(n)]


def run_conditions(config: dict, seed: int, conditions: dict[str, dict]) -> dict[str, dict[str, np.ndarray]]:
    """{condition: {measure: one value a simulation}}."""
    seeds = sim_seeds(seed, int(config["n_sims"]))
    jobs = [(name, s) for s in seeds for name in conditions]
    rows: dict[tuple, dict] = {}
    with ThreadPoolExecutor(int(config.get("workers", 1))) as pool:
        for (name, s), row in zip(jobs, pool.map(lambda j: simulate(config, j[1], **conditions[j[0]]), jobs)):
            rows[name, s] = row
            _progress(len(rows), len(jobs))
    return {name: {k: np.array([rows[name, s][k] for s in seeds]) for k in rows[name, seeds[0]]} for name in conditions}


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


def _series(runs: dict, derived: dict) -> dict:
    flat = {f"{c}_{k}": v for c, m in runs.items() for k, v in m.items()}
    return {"features": _table({k: v.mean() for k, v in flat.items()}),
            "sd": _table({k: v.std(ddof=1) if v.size > 1 else 0.0 for k, v in flat.items()}),
            "derived": _table(derived)}


def _ei(runs: dict) -> dict[str, float]:
    return {c: float(m["ei"].mean()) for c, m in runs.items()}


def rank_corr(x, y) -> float:
    """Spearman's rank correlation (ties get their mean rank)."""
    def ranks(a):
        a = np.asarray(a, dtype=float)
        return (a[:, None] > a[None]).sum(1) + ((a[:, None] == a[None]).sum(1) - 1) / 2.0
    a, b = ranks(x), ranks(y)
    return 0.0 if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------- cells

def _crossings(v: np.ndarray, thr: float) -> np.ndarray:
    return (v[:, :-1] < thr) & (v[:, 1:] >= thr)


def cells(config: dict, seed: int) -> dict:
    """Unconnected cells under constant current. Nothing here is random; `seed` is unused."""
    dt, fourth = float(config.get("dt_ms", 0.01)), bool(config.get("th_k_fourth", False))
    settle, count = float(config["settle_ms"]), float(config["count_ms"])
    m = round((settle + count) / dt)
    rate = {}
    for pop, thr in (("stn", -10.0), ("gp", -10.0), ("th", -40.0)):
        amps = np.array([0.0, *map(float, config[f"{pop}_amps"])])
        v = single_cell(pop, np.repeat(amps[:, None], m, axis=1), dt_ms=dt, th_k_fourth=fourth)
        rate[pop] = _crossings(v, thr)[:, round(settle / dt):].sum(1) / count * 1000.0
    derived = {f"{p}_silent_rate": rate[p][0] for p in rate}
    for p in ("gp", "th"):
        amps, r = np.array(config[f"{p}_amps"], dtype=float), rate[p][1:]
        half = len(r) // 2
        derived[f"{p}_rank_corr"] = rank_corr(amps, r)
        first, last = (r[half] - r[0]) / (amps[half] - amps[0]), (r[-1] - r[half]) / (amps[-1] - amps[half])
        derived[f"{p}_slope_ratio"] = last / first if first > 0 else float("inf")
    out = {"derived": _table(derived)}
    for p in rate:
        out[f"{p}_fi"] = {"x": [0.0, *map(float, config[f"{p}_amps"])], "y": [float(r) for r in rate[p]]}
    return out


# ---------------------------------------------------------------- the network

BASE = {"healthy": {"state": "healthy"}, "pd": {}}


def network(config: dict, seed: int) -> dict:
    runs = run_conditions(config, seed, BASE | {"dbs130": {"targets": {"stn": 1.0}}})
    d = {}
    for p in ("stn", "gpe", "gpi"):
        r = {c: float(runs[c][f"{p}_rate"].mean()) for c in runs}
        d |= {f"{p}_pd_minus_healthy": r["pd"] - r["healthy"], f"{p}_dbs_minus_pd": r["dbs130"] - r["pd"]}
    e = _ei(runs)
    return _series(runs, d | {"ei_pd_minus_healthy": e["pd"] - e["healthy"], "ei_pd_minus_dbs": e["pd"] - e["dbs130"]})


def frequency(config: dict, seed: int) -> dict:
    freqs = [float(f) for f in config["freqs_hz"]]
    runs = run_conditions(config, seed, BASE | {f"f{f:g}": {"targets": {"stn": 1.0}, "freq_hz": f} for f in freqs})
    e = _ei(runs)
    at = lambda lo, hi: [e[f"f{f:g}"] for f in freqs if lo <= f <= hi]  # noqa: E731
    out = _series(runs, {
        "low_over_pd": np.mean(at(0, 40)) / e["pd"],
        "mid_rank_corr": rank_corr([f for f in freqs if 40 <= f <= 100], at(40, 100)),
        "drop_40_to_100": e["f40"] - e["f100"],
        "high_minus_healthy": np.mean(at(100.001, np.inf)) - e["healthy"]})
    out["ei_curve"] = {"x": freqs, "y": [e[f"f{f:g}"] for f in freqs]}
    return out


def _profiles(profiles: dict, local: str) -> dict:
    return {k: {"targets": {local: a, FIBERS[local]: b}} for k, (a, b) in profiles.items()}


def stn_dbs(config: dict, seed: int) -> dict:
    runs = run_conditions(config, seed, BASE | _profiles(MONKEYS, "stn"))
    e = _ei(runs)
    d = {f"{m}_gain": e[f"{m}_ineffective"] - e[f"{m}_effective"] for m in ("R7160", "R370")}
    d |= {f"{k}_monkey_gap": e[f"R7160_{k}"] - e[f"R370_{k}"] for k in ("ineffective", "effective")}
    return _series(runs, d)


def gpi_dbs(config: dict, seed: int) -> dict:
    runs = run_conditions(config, seed, BASE | _profiles(CONTACTS, "gpi"))
    e = _ei(runs)
    mid = {v: (e[f"C1_{v}"] + e[f"C2_{v}"]) / 2 for v in ("2V", "5V")}
    edge = {v: (e[f"C0_{v}"] + e[f"C3_{v}"]) / 2 for v in ("2V", "5V")}
    d = {f"edge_minus_middle_{v}": edge[v] - mid[v] for v in mid}
    d["min_2V_minus_5V"] = min(e[f"C{i}_2V"] - e[f"C{i}_5V"] for i in range(4))
    d["mean_2V_minus_5V"] = float(np.mean([e[f"C{i}_2V"] - e[f"C{i}_5V"] for i in range(4)]))
    d["middle_2V_minus_edge_5V"] = mid["2V"] - edge["5V"]
    return _series(runs, d)


def grid(config: dict, seed: int) -> dict:
    """Every pair of `levels` (percent) of local cells and passing fibers. `target` is stn or gpi, `mode` dbs
    or lesion."""
    local, mode = config["target"], config["mode"]
    levels = [int(x) for x in config["levels"]]
    key = {"dbs": "targets", "lesion": "lesion"}[mode]
    pairs = [(a, b) for a in levels for b in levels if a or b]
    runs = run_conditions(config, seed, BASE | {
        f"lc{a}_fop{b}": {key: {local: a / 100, FIBERS[local]: b / 100}} for a, b in pairs})
    e = _ei(runs)
    ei = [e["pd"], *(e[f"lc{a}_fop{b}"] for a, b in pairs)]
    pairs = [(0, 0), *pairs]
    ei = np.array(ei)
    a, b = np.array(pairs).T
    lc, fop = e["lc100_fop0"], e["lc0_fop100"]
    d = {"total_rank_corr": rank_corr(a + b, ei),
         "lc_only_minus_pd": lc - e["pd"], "fop_only_minus_pd": fop - e["pd"], "fop_only_minus_lc_only": fop - lc,
         "fop_only_minus_healthy": fop - e["healthy"], "lc_only_minus_healthy": lc - e["healthy"],
         "more_lc_minus_more_fop": float(ei[a > b].mean() - ei[b > a].mean())}
    out = _series(runs, d)
    out["ei_by_total"] = {"x": [float(x) for x in (a + b) / 2], "y": [float(x) for x in ei]}
    return out
