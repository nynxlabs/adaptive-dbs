"""pawtrace panel entries for Ortone et al. 2023 (`fn(config, seed) -> series`).

ortone2023-rates     section 1.1, Fig. 2 caption: firing rates of the full network at three dopamine settings
ortone2023-opto      sections 1.6, 2.5: less cortex input, STN up and down, GPe held down
ortone2023-dopamine  section 2.4: D2 and STN frequencies and beta against dopamine loss, large network
ortone2023-loops     section 2.1, Eq. 6: the two loops apart. **Needs three outside rates we didn't find in the paper**
ortone2023-helpers   section 1.4 (similar work): the helpers' mean rates against those of the populations they stand in for, before any frequency

A seed draws networks, starts and noise. `rates` and `helpers` simulate one network per setting; the others average the paper's 4 repeats
inside a seed. Config: `readings` (params.Readings), `keep_ms`, `warmup_ms`, `n`, `repeats`; `dopamine`, the settings of D_d from
low to high (`rates` takes three, the reference in the middle); `low` for `opto`; `eps` and `helper_rates_khz` for `loops` and `helpers`.
Threads: SCRUFF_WIDTH, one simulation each.

Only `rates` and `helpers` have been run so far; their scores are in the circuit's README.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from plants.parkinsons.ortone2023 import Layout, Network, Readings, full_model, simulate, two_loop_model
from plants.parkinsons.ortone2023 import analysis as a
from plants.parkinsons.ortone2023 import params as p


def _table(d: dict[str, float]) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _curve(x, y) -> dict:
    return {"x": [float(v) for v in x], "y": [float(v) for v in y], "kind": "curve"}


def _runs(config: dict, seed: int, cases: list[tuple[Layout, dict]], repeats: int, names: tuple[str, ...], beta: bool = True) -> list[dict]:
    """`cases` are layouts with `Network` options. Per case: each measure of each population, averaged over the repeats."""
    readings = Readings(**config.get("readings", {}))

    def one(job):
        i, rep = job
        layout, options = cases[i]
        record = simulate(Network(layout, [seed, i, rep], readings=readings, **options), config["keep_ms"], config["warmup_ms"])
        if not beta:
            return {k: {"rate": record.rate(k)} for k in names}
        rng = np.random.default_rng([seed, i, rep, 1])
        return {k: a.measures(record, k, rng) for k in names}

    with ThreadPoolExecutor(int(os.environ.get("SCRUFF_WIDTH") or 1)) as pool:
        done = list(pool.map(one, [(i, r) for i in range(len(cases)) for r in range(repeats)]))
    out = []
    for i in range(len(cases)):
        reps = done[i * repeats: (i + 1) * repeats]
        out.append({k: {m: float(np.mean([r[k][m] for r in reps])) for m in reps[0][k]} |
                    {f"{m}_sd": float(np.std([r[k][m] for r in reps], ddof=1)) for m in reps[0][k] if repeats > 1} for k in names})
    return out


def rates(config: dict, seed: int) -> dict:
    names = tuple(p.SIZES)
    got = _runs(config, seed, [(full_model(d, config["n"]), {}) for d in config["dopamine"]], 1, names, beta=False)
    low, ref, high = ({k: r[k]["rate"] for k in names} for r in got)
    table = {f"{k}_ref": ref[k] for k in names} | {f"{k}_{at}": x[k] for k in ("D1", "D2") for at, x in (("low", low), ("high", high))}
    table |= {"D2_rise": high["D2"] - low["D2"], "D1_fall": low["D1"] - high["D1"]}
    return {"features": _table(table)} | {k: _curve(config["dopamine"], [r[k]["rate"] for r in got]) for k in names}


def opto(config: dict, seed: int) -> dict:
    ill = full_model(p.OPTO_DOPAMINE, config["n"])
    cases = {
        "off": (ill, {}),
        "cortex": (ill, {"ext_scale": {"STN": p.CORTEX_OFF_STN}, "motor_scale": dict.fromkeys(("D1", "D2", "FSN"), p.CORTEX_OFF_MOTOR)}),
        "stn_down": (ill, {"ext_scale": {"STN": p.STN_KAPPA[0]}}),
        "stn_up": (ill, {"ext_scale": {"STN": p.STN_KAPPA[1]}}),
        "gpe": (ill, {"extra_current": p.GPE_OFF_PA}),
        "low": (full_model(config["low"], config["n"]), {}),
    }
    names = ("STN", "GPTI", "GPTA", "D2")
    got = dict(zip(cases, _runs(config, seed, list(cases.values()), config["repeats"], names)))
    table = {f"{k}_{case}_{m}": v for case, r in got.items() for k in names for m, v in r[k].items()}
    off = got["off"]["STN"]["rate"]
    table |= {f"{case}_change": 100.0 * (got[case]["STN"]["rate"] / off - 1.0) if off > 0 else float("nan") for case in ("cortex", "gpe")}
    return {"features": _table(table)}


def dopamine(config: dict, seed: int) -> dict:
    names, big, grid = ("STN", "D2"), config["n"], config["dopamine"]
    cases = [(full_model(d, big), {}) for d in grid] + [(full_model(grid[-1], 1), {})]
    *sweep, small = _runs(config, seed, cases, config["repeats"], names)
    gap = [abs(r["STN"]["freq"] - r["D2"]["freq"]) for r in sweep]
    table = {"gap_low": gap[0], "gap_high": gap[-1], "gap_closes": gap[0] - gap[-1]}
    for k in names:
        table |= {f"{k}_beta_low": sweep[0][k]["beta"], f"{k}_beta_high": sweep[-1][k]["beta"], f"{k}_beta_small": small[k]["beta"],
                  f"{k}_excess_high": sweep[-1][k]["excess"]}
    curves = {f"{k}_{m}": _curve(grid, [r[k][m] for r in sweep]) for k in names for m in ("freq", "peak", "beta", "rate")}
    return {"features": _table(table)} | curves


def loops(config: dict, seed: int) -> dict:
    layout = two_loop_model(config["helper_rates_khz"], config["eps"], config["dopamine"], config["n"])  # refuses missing rates
    names = tuple(q.name for q in layout.populations)
    got, = _runs(config, seed, [(layout, {})], config["repeats"], names)
    return {"features": _table({f"{k}_{m}": v for k in names for m, v in got[k].items()})}


# helper: the populations it stands in for (section 1.4)
HELPER_PAIRS = {"D2*": ("D2",), "STN*": ("STN",), "GPTI*": ("GPTI-A", "GPTI-B")}


def helpers(config: dict, seed: int) -> dict:
    """Section 1.4: does each helper fire at the mean rate of the population it stands in for? One network; rates only, no spectrum."""
    layout = two_loop_model(config["helper_rates_khz"], config["eps"], config["dopamine"], config["n"])
    names = tuple(q.name for q in layout.populations)
    got, = _runs(config, seed, [(layout, {})], 1, names, beta=False)
    rate = {k: got[k]["rate"] for k in names}
    ratios = {f"{h}/{k}": rate[h] / rate[k] if rate[k] > 0 else float("nan") for h, ks in HELPER_PAIRS.items() for k in ks}
    return {"features": _table({f"{k}_rate": v for k, v in rate.items()} | ratios)}
