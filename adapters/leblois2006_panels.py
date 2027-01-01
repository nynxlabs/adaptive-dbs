"""pawtrace panel entries for Leblois et al. 2006 (`fn(config, seed) -> series`).

leblois2006-reduced     Figs. 3-5: rest rates, onset frequency and the four regimes of the reduced model (no noise: the seed does nothing)
leblois2006-rest        rates of the full network without input, at D = 100%
leblois2006-dopamine    Fig. 9A and text: rhythm and mean rates at rest against dopamine. Not run yet
leblois2006-selection   Figs. 8-10, 12: response to the movement input at several dopamine levels. Not run yet

A seed draws the network, thresholds and noise. Config: `readings` (params.Readings) and the settings each function reads.
Threads: SCRUFF_WIDTH, one simulation each; run with OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from plants.parkinsons.leblois2006 import Network, Readings, detailed, movement_input, reduced, striatal_input
from plants.parkinsons.leblois2006 import analysis as an
from plants.parkinsons.leblois2006 import params as p

CTX, STR, STN, GPI, TH = range(5)


def _table(d: dict[str, float]) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _curve(x, y) -> dict:
    return {"x": [float(v) for v in x], "y": [float(v) for v in y], "kind": "curve"}


def _map(fn, jobs):
    with ThreadPoolExecutor(int(os.environ.get("SCRUFF_WIDTH") or 1)) as pool:
        return list(pool.map(fn, jobs))


def _steps(ms: float) -> int:
    return round(ms / p.DT)


def _split(a: float, b: float) -> float:
    """(a - b) / (a + b); 0 when both are silent."""
    return (a - b) / (a + b) if a + b > 0 else 0.0


def reduced_regimes(config: dict, seed: int) -> dict:
    del seed
    table = {f"onset_hz_{d:g}ms": an.onset_frequency(d, p.TAU) for d in config["onset_delays_ms"]}
    rest = Network(reduced(config["g_str_ctx"]["broken"])).advance(_steps(config["settle_ms"])).full[-1].mean(axis=1) * p.RATE_PER_UNIT
    table |= {f"rest_{q}": rest[i] for i, q in enumerate(p.POPULATIONS)}
    settle, keep = _steps(config["settle_ms"]), _steps(config["keep_ms"])
    for name, g in config["g_str_ctx"].items():
        params = reduced(g)
        # Constant input, plus Eq. 9's brief striatal bias. The middle of the range where every population can be active, capped at
        # T_Ctx, above which the input alone keeps a cortex active.
        lo, hi = an.linear_window(params)
        run = Network(params).advance(settle + keep, ctx=(lo + min(hi, params.threshold["ctx"])) / 2, striatum=striatal_input(settle + keep, 0.0, p.H_STR))
        end = run.full[settle:]
        ctx = end[:, CTX].mean(axis=0)
        freq, size = an.rhythm(end[:, CTX].mean(axis=1), p.DT)
        table |= {f"{name}_split": _split(*ctx), f"{name}_ctx2": ctx[1] * p.RATE_PER_UNIT, f"{name}_hz": freq,
                  f"{name}_swing": size / ctx.mean() if ctx.mean() > 0 else 0.0}
        # Movement input, then nothing for `after_ms`: does the choice outlast the input?
        steps = settle + _steps(p.D_MVT + config["after_ms"])
        onset = config["settle_ms"]
        run = Network(params).advance(steps, ctx=movement_input(steps, onset, p.H_CTX), striatum=striatal_input(steps, onset, p.H_STR))
        table[f"{name}_split_after"] = _split(*run.full[-_steps(200):, CTX].mean(axis=0))
    return {"features": _table(table)}


def _rest(config: dict, seed: int, dopamine: float):
    net = Network(detailed(dopamine, Readings(**config.get("readings", {}))), [seed])  # one seed, one wiring at every dopamine level
    net.advance(_steps(config["warmup_ms"]))
    return net.advance(_steps(config["keep_ms"]))


def rest(config: dict, seed: int) -> dict:
    run = _rest(config, seed, 100.0)
    mean = run.full.mean(axis=0) * p.RATE_PER_UNIT  # [population, circuit]
    table = {q: mean[i].mean() for i, q in enumerate(p.POPULATIONS)}
    each = run.per_neuron[STR].ravel() * p.RATE_PER_UNIT
    table |= {"str_quiet": np.mean(each < config["quiet_hz"]), "ctx_split": abs(_split(*mean[CTX])), "gpi_split": abs(_split(*mean[GPI])),
              "gpi_swing": np.mean([an.rhythm(run.sample[:, GPI, k], run.dt)[1] / max(run.sample[:, GPI, k].mean(), 1e-12) for k in range(2)])}
    return {"features": _table(table)}


def dopamine(config: dict, seed: int) -> dict:
    grid = config["dopamine"]

    def one(d):
        run = _rest(config, seed, d)
        both = [an.rhythm(run.sample[:, GPI, k], run.dt) for k in range(2)]
        gpi, ctx = (float(run.full[:, i].mean()) * p.RATE_PER_UNIT for i in (GPI, CTX))
        size = float(np.mean([b[1] for b in both])) * p.RATE_PER_UNIT
        return {"hz": float(np.mean([b[0] for b in both])), "size": size, "swing": size / gpi if gpi > 0 else 0.0, "gpi": gpi, "ctx": ctx}

    got = dict(zip(grid, _map(one, grid)))
    rhythmic = [d for d in grid if got[d]["swing"] >= config["swing_min"]]
    ratio = lambda a, b: a / b if b > 0 else float("nan")  # noqa: E731
    table = {"onset": max(rhythmic, default=-1.0), "hz_20": got[20]["hz"], "hz_0": got[0]["hz"], "swing_20": got[20]["swing"], "swing_100": got[100]["swing"],
             "size_ratio": ratio(got[0]["size"], got[20]["size"]),
             "gpi_change_max": max(abs(ratio(got[d]["gpi"], got[100]["gpi"]) - 1) for d in grid), "ctx_rise": ratio(got[0]["ctx"], got[100]["ctx"]) - 1}
    return {"features": _table(table)} | {k: _curve(grid, [got[d][k] for d in grid]) for k in ("hz", "size", "swing", "gpi", "ctx")}


def selection(config: dict, seed: int) -> dict:
    readings = Readings(**config.get("readings", {}))
    before = _steps(500)
    jobs = [(d, h, t) for d, h in config["cases"] for t in range(config["trials"])]

    def one(job):
        d, h, trial = job
        params = detailed(d, readings)
        net = Network(params, [seed])  # the paper repeats one network with new noise
        net._rng = np.random.default_rng([seed, trial, round(d), round(1000 * h)])
        # The input comes at a random moment of the rhythm, or every trial would swing in step and the trial average would hide it.
        onset = config["warmup_ms"] + p.DT * net._rng.integers(_steps(config["jitter_ms"]))
        steps, (lo, hi) = _steps(onset + p.D_MVT), (_steps(onset + t) for t in config["window_ms"])
        run = net.advance(steps, ctx=movement_input(steps, onset, h), striatum=striatal_input(steps, onset, p.H_STR))
        return run.full[_steps(onset) - before: _steps(onset)].mean(axis=0), run.full[lo:hi].mean(axis=0), run.full[lo:hi, GPI].mean(axis=1)

    done = _map(one, jobs)
    table = {}
    for i, (d, h) in enumerate(config["cases"]):
        mine = done[i * config["trials"]: (i + 1) * config["trials"]]
        base, act = (np.mean([m[j] for m in mine], axis=0) * p.RATE_PER_UNIT for j in (0, 1))
        trace = np.array([m[2] for m in mine]) * p.RATE_PER_UNIT
        name = f"d{d:g}" + ("" if h == p.H_CTX else "_strong")
        table |= {f"{name}_ctx_split": _split(*act[CTX]), f"{name}_gpi_split": _split(*act[GPI]), f"{name}_gpi": act[GPI].mean(), f"{name}_ctx": act[CTX].mean(),
                  f"{name}_ctx1_gain": act[CTX, 0] - base[CTX, 0], f"{name}_ctx2_gain": act[CTX, 1] - base[CTX, 1],
                  f"{name}_th_ratio": act[TH].mean() / base[TH].mean() if base[TH].mean() > 0 else float("nan"),
                  f"{name}_gpi_wobble": float((trace - trace.mean(axis=0)).std())}  # around the trial average, so the evoked bump drops out
    ratio = lambda a, b: table[a] / table[b] if table[b] > 0 else float("nan")  # noqa: E731
    table |= {"gpi_depleted": ratio("d0_gpi", "d100_gpi"), "ctx_depleted": ratio("d0_ctx", "d100_ctx"),
              "wobble_strong": ratio("d20_strong_gpi_wobble", "d20_gpi_wobble")}
    for d in (70, 20):
        # What is left of the choice. 1 if there was none at D = 100%: nothing to lose isn't a loss.
        table[f"d{d}_choice_left"] = abs(table[f"d{d}_ctx_split"]) if table["d100_ctx_split"] >= config["choice_min"] else 1.0
    return {"features": _table(table)}
