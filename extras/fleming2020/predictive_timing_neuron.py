# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""NEURON check of ``twin/studies/predictive_timing_low.py``: the same amplitudes on the original Fleming 2020 circuit.

    M="uv run python -m extras.fleming2020.predictive_timing_neuron"
    $M run --pattern blind --seed 0       # one run: 30 s, the constant 12 s (resumes)
    $M judge                              # once, when all eight are done

NEURON seeds 0 and 1 play burst signals 1 and 2, as GPU seeds 450 and 451 do, so each run gets that GPU copy's
amplitudes call by call. The rule compares the mean of two NEURON seeds with 20 GPU seeds.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from adapters.scenarios.fleming2020_selftuning import load_result
from extras.fleming2020 import burst_runs as br
from extras.fleming2020.plant import ROOT

OUT = ROOT / "runs" / "predictive-timing-neuron"
TWIN = ROOT / "runs" / "predictive-timing-low" / "final"
PATTERNS, SEEDS, GPU_SEED = ("off", "on_time", "constant", "blind"), (0, 1), {0: 450, 1: 451}
RIVALS = ("constant", "blind")
CALLS = {"off": 1500, "on_time": 1500, "blind": 1500, "constant": 600}     # 30 s, and 12 s for the difference that is easy to see
READ_LAG_CALLS = 6      # as in predictive_timing.py: the reading saved with call k covers calls k-9 to k-4, about


# ---------------------------------------------------------------- the GPU run


def twin(folder: Path = TWIN):
    """({(pattern, GPU seed): (amplitudes, beta)}, {GPU seed: scored calls}) of the finished GPU run."""
    facts = json.loads((folder / "table.json").read_text())["patterns"]
    with np.load(folder / "table.npz") as z:
        keys = [str(x).rsplit("/", 1) for x in z["labels"]]
        got = {(c, int(s)): (a, b) for (c, s), a, b in zip(keys, z["amp"], z["beta_end"], strict=True)}
    return got, {int(s): f["window"] for s, f in facts.items()}


def suppression(beta, off, window, calls: int = br.N_CALLS) -> float:
    """Over the scored window, cut off after ``calls`` calls."""
    k = slice(window[0] + READ_LAG_CALLS, min(window[1] + READ_LAG_CALLS, calls))
    return 100.0 * (1.0 - float(np.mean(np.asarray(beta, float)[k])) / float(np.mean(np.asarray(off, float)[k])))


def lead(beta: dict, seeds, windows, rival: str) -> np.ndarray:
    """Per seed: suppression of ``on_time`` minus the rival's, both over the calls the rival is run for."""
    return np.array([suppression(beta["on_time", s], beta["off", s], w, CALLS[rival]) - suppression(beta[rival, s], beta["off", s], w, CALLS[rival])
                     for s, w in zip(seeds, windows, strict=True)])


# ---------------------------------------------------------------- the rule


def limits(gpu: np.ndarray) -> dict:
    """From the GPU's per-seed differences alone. ``needed``: what the mean of two seeds must beat to be more than
    noise (one-sided 2.5 %). ``allowed``: how far it may be from the GPU mean (5 % shared by the two rivals)."""
    n, sd = len(gpu), float(gpu.std(ddof=1))
    return {"gpu_mean": float(gpu.mean()), "gpu_sd": sd, "needed": float(stats.t.ppf(0.975, n - 1)) * sd * math.sqrt(1 / len(SEEDS)),
            "allowed": float(stats.t.ppf(1 - 0.05 / len(RIVALS) / 2, n - 1)) * sd * math.sqrt(1 / len(SEEDS) + 1 / n)}


def reading(neuron: np.ndarray, lim: dict) -> str:
    gap = float(neuron.mean()) - lim["gpu_mean"]
    if gap < -lim["allowed"]:
        return "disagrees"
    return "agrees" if (neuron > 0).all() and neuron.mean() > lim["needed"] and gap <= lim["allowed"] else "unclear"


def verdict(readings) -> str:
    return "disagrees" if "disagrees" in readings else "agrees" if set(readings) == {"agrees"} else "unclear"


# ---------------------------------------------------------------- runs


def run_id(pattern: str, seed: int) -> str:
    return f"predictive-timing-low-{pattern}-s{seed}"


def run(pattern: str, seed: int, out: Path, ss_root) -> None:
    amps = twin()[0][pattern, GPU_SEED[seed]][0][:CALLS[pattern]]
    r = br.play(amps, pattern, seed, run_id(pattern, seed), out, ss_root,
                {"study": "predictive-timing-low", "pattern": pattern, "gpu_seed": GPU_SEED[seed]})
    print("complete:", r.complete)


# ---------------------------------------------------------------- the judgment


def judge(out: Path) -> dict:
    gpu, windows = twin()
    beta = {}
    for s in SEEDS:
        models = set()
        for p in PATTERNS:
            path = out / f"{run_id(p, s)}.json"
            if not path.exists():
                raise SystemExit(f"{path.stem} isn't there")
            r = load_result(path)
            br.check_bursts_played(out / f"{path.stem}.history.json", s, CALLS[p])
            if not r.complete or r.steps["delivered_mA"] != gpu[p, GPU_SEED[s]][0][:CALLS[p]].tolist():
                raise SystemExit(f"{path.stem} isn't finished or didn't play the GPU run's amplitudes")
            models.add(json.dumps(r.plant["identity"], sort_keys=True))
            beta[p, s] = r.steps["beta_end"]
        if len(models) != 1:
            raise SystemExit(f"seed {s}: its runs have other model code or bursts from each other")
    if not all(np.isfinite(np.array(b, float)).all() for b in beta.values()):
        raise SystemExit("a run holds beta readings that aren't numbers")
    n = {p: np.array([suppression(beta[p, s], beta["off", s], windows[GPU_SEED[s]], CALLS[p]) for s in SEEDS]) for p in PATTERNS[1:]}
    g = {p: np.array([suppression(gpu[p, s][1], gpu["off", s][1], w, CALLS[p]) for s, w in windows.items()]) for p in PATTERNS[1:]}
    gpu_beta = {k: b for k, (_, b) in gpu.items()}
    res = {"suppression": {p: {"neuron": n[p].tolist(), "gpu_mean": float(g[p].mean()), "gpu_sd": float(g[p].std(ddof=1))} for p in PATTERNS[1:]},
           "on_time_minus": {}}
    same = [i for i, s in enumerate(windows) if s % 10 in (0, 1)]       # GPU seeds with the same two burst signals
    for r_ in RIVALS:
        d, dg = lead(beta, SEEDS, [windows[GPU_SEED[s]] for s in SEEDS], r_), lead(gpu_beta, windows, windows.values(), r_)
        lim = limits(dg)
        res["on_time_minus"][r_] = {"neuron": d.tolist(), "neuron_mean": float(d.mean()), **lim, "gpu_same_signals": dg[same].tolist(),
                                    "reading": reading(d, lim)}
    return {"verdict": verdict([x["reading"] for x in res["on_time_minus"].values()]), **res}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "limits", "judge"))
    ap.add_argument("--pattern", choices=PATTERNS)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--ss-root")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if a.pattern is None or a.seed is None:
            ap.error("run needs --pattern and --seed")
        return run(a.pattern, a.seed, a.out, a.ss_root)
    if a.cmd == "limits":
        gpu, windows = twin()
        beta = {k: b for k, (_, b) in gpu.items()}
        return print(json.dumps({r: limits(lead(beta, windows, windows.values(), r)) for r in RIVALS}, indent=1))
    path = a.out / "verdict.json"
    if path.exists():
        raise SystemExit(f"judged already: {path}")
    res = judge(a.out)
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
