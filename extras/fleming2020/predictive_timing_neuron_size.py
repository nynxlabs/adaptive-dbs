# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""How big is the lead of on-time pulses over the blind rhythm in NEURON? Four new seeds, after the closed check in
``predictive_timing_neuron.py``, whose circuit, playback, scored window and beta reading it uses.

    M="uv run python -m extras.fleming2020.predictive_timing_neuron_size"
    $M run --pattern blind --seed 202     # one 30 s run (resumes)
    $M judge                              # once, when all twelve are done

NEURON seed s plays burst signal s mod 10 + 1, so seeds 202-205 play signals 3 to 6, as GPU seeds 452-455 do. Each
run gets that GPU copy's amplitudes call by call.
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
from extras.fleming2020 import predictive_timing_neuron as pn
from extras.fleming2020.plant import ROOT

OUT = ROOT / "runs" / "predictive-timing-neuron-size"
PATTERNS, SEEDS = ("off", "on_time", "blind"), (202, 203, 204, 205)
GPU_SEED = {s: s + 250 for s in SEEDS}
MARGIN = 3.0            # points: the margin of every study in this line
FIRST_CHECK = "verdict.json"


def run_id(pattern: str, seed: int) -> str:
    return f"predictive-timing-size-{pattern}-s{seed}"


def run(pattern: str, seed: int, out: Path, ss_root) -> None:
    amps = pn.twin()[0][pattern, GPU_SEED[seed]][0]
    r = br.play(amps, pattern, seed, run_id(pattern, seed), out, ss_root,
                {"study": "predictive-timing-neuron-size", "pattern": pattern, "gpu_seed": GPU_SEED[seed]})
    print("complete:", r.complete)


# ---------------------------------------------------------------- the lead


def parts(seed: int, window) -> dict[str, np.ndarray]:
    """{part: which of the 1500 readings count}: all scored ones, and those in bursts and in gaps (the drive 150 ms
    before the reading, the middle of what it covers), as in the GPU study."""
    k = np.arange(br.N_CALLS)
    inside = (k >= window[0] + pn.READ_LAG_CALLS) & (k < window[1] + pn.READ_LAG_CALLS)
    t, nA = (np.array(x) for x in zip(*br.burst_schedule(seed), strict=True))
    high = nA[np.searchsorted(t, 8020.0 + 20.0 * (k + 1) - 150.0 + 1e-6, side="right") - 1] > 0.235
    return {"whole": inside, "bursts": inside & high, "gaps": inside & ~high}


def leads(on, blind, off, masks) -> dict[str, float]:
    """Points of beta suppression, % of the same seed's DBS off over the same readings."""
    on, blind, off = (np.asarray(x, float) for x in (on, blind, off))
    return {p: float(100.0 * (blind[m].mean() - on[m].mean()) / off[m].mean()) for p, m in masks.items()}


def interval(x: np.ndarray, gpu_sd: float, n_gpu: int) -> dict:
    """95 % interval of the mean of NEURON seeds. A few seeds can't tell their own spread, so it uses the GPU's; if the
    seeds spread clearly more than that (one-sided F test, 5 %), their own."""
    n, mean, own = len(x), float(np.mean(x)), float(np.std(x, ddof=1))
    limit = gpu_sd * math.sqrt(stats.f.ppf(0.95, n - 1, n_gpu - 1))
    h_gpu = float(stats.t.ppf(0.975, n_gpu - 1)) * gpu_sd / math.sqrt(n)
    h_own = float(stats.t.ppf(0.975, n - 1)) * own / math.sqrt(n)
    h = h_own if own > limit else h_gpu
    return {"seeds": [float(v) for v in x], "mean": mean, "ci95": [mean - h, mean + h], "own_sd": own, "own_sd_limit": limit,
            "spread": "own" if own > limit else "gpu", "ci95_own_spread": [mean - h_own, mean + h_own]}


def verdict(r: dict, before: float) -> str:
    """``before``: the first check's mean, which "doesn't hold" must rule out."""
    if r["mean"] < MARGIN and r["ci95"][1] < before:
        return "doesn't hold"
    return "holds" if r["mean"] >= MARGIN and r["ci95"][0] > 0 else "unclear"


def against_gpu(x, gpu) -> dict:
    """NEURON's mean minus the GPU's 20-seed mean, 95 % interval with the GPU's spread."""
    gpu = np.asarray(gpu, float)
    gap = float(np.mean(x) - gpu.mean())
    half = float(stats.t.ppf(0.975, len(gpu) - 1)) * float(gpu.std(ddof=1)) * math.sqrt(1 / len(x) + 1 / len(gpu))
    return {"mean": gap, "ci95": [gap - half, gap + half]}


# ---------------------------------------------------------------- the judgment


def finished(out: Path, pattern: str, seed: int, gpu):
    path = out / f"{run_id(pattern, seed)}.json"
    if not path.exists():
        raise SystemExit(f"{path.stem} isn't there")
    r = load_result(path)
    br.check_bursts_played(out / f"{path.stem}.history.json", seed)
    if not r.complete or r.steps["delivered_mA"] != gpu[pattern, GPU_SEED[seed]][0].tolist():
        raise SystemExit(f"{path.stem} isn't finished or didn't play the GPU run's amplitudes")
    if not np.isfinite(np.array(r.steps["beta_end"], float)).all():
        raise SystemExit(f"{path.stem} holds beta readings that aren't numbers")
    return r


def judge(out: Path, first: Path) -> dict:
    gpu, windows = pn.twin()
    old = json.loads((first / FIRST_CHECK).read_text())["on_time_minus"]["blind"]["neuron"]
    runs = {(p, s): finished(out, p, s, gpu) for s in SEEDS for p in PATTERNS}
    for s in SEEDS:
        if len({json.dumps(runs[p, s].plant["identity"], sort_keys=True) for p in PATTERNS}) != 1:
            raise SystemExit(f"seed {s}: its runs have other model code or bursts from each other")
    if len({r.plant["identity"]["model_sha256"] for r in runs.values()}) != 1:
        raise SystemExit("the seeds ran on different model code")
    neuron = {s: leads(*(runs[p, s].steps["beta_end"] for p in ("on_time", "blind", "off")), parts(s, windows[GPU_SEED[s]])) for s in SEEDS}
    on_gpu = {g: leads(*(gpu[p, g][1] for p in ("on_time", "blind", "off")), parts(g, w)) for g, w in windows.items()}
    g = np.array([x["whole"] for x in on_gpu.values()])
    sd, n = float(g.std(ddof=1)), len(g)
    new = interval(np.array([neuron[s]["whole"] for s in SEEDS]), sd, n)
    return {"verdict": verdict(new, float(np.mean(old))), "four_new_seeds": new,
            "all_six_including_the_two_already_seen": interval(np.array([*old, *new["seeds"]]), sd, n),
            "gpu": {"mean": float(g.mean()), "sd": sd, "same_amplitudes": [on_gpu[GPU_SEED[s]]["whole"] for s in SEEDS]},
            "neuron_minus_gpu_mean": against_gpu(new["seeds"], g),
            "described": {p: {"neuron": [neuron[s][p] for s in SEEDS], "gpu_same_amplitudes": [on_gpu[GPU_SEED[s]][p] for s in SEEDS],
                              "gpu_mean": float(np.mean([x[p] for x in on_gpu.values()])),
                              "neuron_minus_gpu_mean": against_gpu([neuron[s][p] for s in SEEDS], [x[p] for x in on_gpu.values()])} for p in ("bursts", "gaps")},
            "suppression": {p: [pn.suppression(runs[p, s].steps["beta_end"], runs["off", s].steps["beta_end"], windows[GPU_SEED[s]])
                                for s in SEEDS] for p in ("on_time", "blind")}}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "judge"))
    ap.add_argument("--pattern", choices=PATTERNS)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--first", type=Path, default=pn.OUT, help="judge: the first check's folder")
    ap.add_argument("--ss-root")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if a.pattern is None or a.seed is None:
            ap.error("run needs --pattern and --seed")
        return run(a.pattern, a.seed, a.out, a.ss_root)
    path = a.out / "verdict.json"
    if path.exists():
        raise SystemExit(f"judged already: {path}")
    res = judge(a.out, a.first)
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
