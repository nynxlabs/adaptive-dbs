"""PARITY.md (c): statistics over seeds, JAX on the GPU (float64 judged; float32 reported) against
the numba backend, with the pre-registered Welch TOST.

Runs: the panels' protocol (panels.py): 500 ms transient, then 10 s analysed, base seed 2016,
networks = seed streams 0..15 (n = 16 per side), conditions healthy; PD; PD + 20 Hz DBS; PD + 130 Hz
DBS. The three PD conditions run as one batch with seed_streams = 16 (network b uses stream
b % 16, as panels.fig11e_dbs does), so every condition has the same 16 networks.

Primary metrics per network and condition:
  1. mean rate (spikes/s per neuron): Str (all 20 MSNs, gap.str_rate_pooling), STN, GPe, GPi, TH, RS
  2. healthy and PD: 13-30 Hz power of the STN, GPe, GPi spectra (mean of per-neuron multitaper
     spectra, analysis.population_spectrum, gap.spectrum_pooling)
  3. PD, PD + 20 Hz, PD + 130 Hz: GPi 7-35 Hz band power (analysis.band_power)
Test: Delta = mean(JAX) - mean(reference), Welch 90 % CI (TOST at alpha 0.05). Equivalent when the
whole CI lies inside +-delta; rates delta = max(10 % of the reference mean, 1.0 spikes/s); band
powers delta = max(15 % of the reference mean for that condition, 5 % of the reference PD mean of
the same population and band, 1e-9). Both sides zero variance: the CI is the point Delta.
Verdict: pass when every metric is equivalent; CI contains 0 but crosses delta: inconclusive;
CI excludes 0 and crosses delta: fail. Paired differences reported as secondary.

    scruff --gpu timeout 3600 uv run --group gpu python -m plants.parkinsons.kumaravelu2016.parity.c_stats
"""
from __future__ import annotations

import argparse
import time

from .. import jaxnet  # noqa: F401  (first: it sets XLA flags before jax starts)

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from ..analysis import band_power, population_spectrum  # noqa: E402
from ..run import simulate  # noqa: E402
from .common import meta, save  # noqa: E402

SEED = 2016
N = 16
TRANSIENT_MS, DURATION_MS = 500.0, 10000.0
PD_FREQS = {"pd": 0.0, "pd_dbs20": 20.0, "pd_dbs130": 130.0}
CONDITIONS = ("healthy", "pd", "pd_dbs20", "pd_dbs130")
RATE_POPS = ("str", "stn", "gpe", "gpi", "th", "rs")
SIDES = {
    "numba": {"backend": "numba"},
    "jax64": {"backend": "jax", "jax_platform": "gpu", "dtype": "float64"},
    "jax32": {"backend": "jax", "jax_platform": "gpu", "dtype": "float32"},
}


def _metrics(res: dict, idx: np.ndarray) -> dict[str, list[float]]:
    """Per-network primary metrics for the networks idx of one simulate() result."""
    r = res["rates"]
    out = {f"rate_{p}": (np.concatenate([r["dstr"], r["idstr"]], axis=1) if p == "str" else r[p])[idx].mean(axis=1).tolist()
           for p in RATE_POPS}
    n_all = r["stn"].shape[0]
    for p in ("stn", "gpe", "gpi"):
        f, s = population_spectrum(res["spikes"][p], n_all, res["t0_ms"], res["t1_ms"])
        out[f"beta_13_30_{p}"] = band_power(f, s, 13.0, 30.0)[idx].tolist()
        if p == "gpi":
            out["band_7_35_gpi"] = band_power(f, s)[idx].tolist()
    return out


def run_side(side: str, seed: int = SEED, extra: dict | None = None) -> dict:
    """All four conditions for one backend: {condition: {metric: [16 values]}}. ``extra`` is plant
    config applied to every side alike (a candidate flag)."""
    plant = {**SIDES[side], **(extra or {})}
    t0 = time.time()
    healthy = simulate({**plant, "state": "healthy", "n_networks": N}, seed, DURATION_MS, None, transient_ms=TRANSIENT_MS)
    out = {"healthy": _metrics(healthy, np.arange(N))}
    t1 = time.time()
    freqs = np.repeat(list(PD_FREQS.values()), N)
    pd = simulate({**plant, "state": "pd", "n_networks": N * len(PD_FREQS), "seed_streams": N}, seed, DURATION_MS,
                  {"dbs": {"freq_hz": freqs}}, transient_ms=TRANSIENT_MS)
    for k, cond in enumerate(PD_FREQS):
        out[cond] = _metrics(pd, np.arange(k * N, (k + 1) * N))
    t2 = time.time()
    return {"metrics": out, "wall_s": {"healthy": t1 - t0, "pd_batch": t2 - t1}}


def primary(cond: str, metric: str) -> bool:
    if metric.startswith("rate_"):
        return True
    if metric.startswith("beta_13_30_"):
        return cond in ("healthy", "pd")
    return metric == "band_7_35_gpi" and cond in PD_FREQS


def welch_ci(x: np.ndarray, y: np.ndarray, level: float = 0.90) -> tuple[float, float, float, float]:
    """Delta = mean(x) - mean(y) and its Welch CI; (delta, lo, hi, df)."""
    d = float(x.mean() - y.mean())
    vx, vy = x.var(ddof=1) / x.size, y.var(ddof=1) / y.size
    if vx + vy == 0:
        return d, d, d, float("inf")
    df = (vx + vy) ** 2 / ((vx ** 2 / (x.size - 1) if vx else 0.0) + (vy ** 2 / (y.size - 1) if vy else 0.0))
    h = stats.t.ppf(0.5 + level / 2, df) * np.sqrt(vx + vy)
    return d, d - h, d + h, float(df)


def paired_ci(x: np.ndarray, y: np.ndarray, level: float = 0.90) -> tuple[float, float, float]:
    d = x - y
    m = float(d.mean())
    sd = d.std(ddof=1)
    if sd == 0:
        return m, m, m
    h = stats.t.ppf(0.5 + level / 2, d.size - 1) * sd / np.sqrt(d.size)
    return m, m - h, m + h


def judge(ref: dict, test: dict) -> dict:
    rows, verdicts = {}, []
    for cond in CONDITIONS:
        for metric, y in ref[cond].items():
            if not primary(cond, metric):
                continue
            y = np.asarray(y)
            x = np.asarray(test[cond][metric])
            ref_mean = float(y.mean())
            if metric.startswith("rate_"):
                tol = max(0.10 * abs(ref_mean), 1.0)
            else:
                pd_mean = float(np.mean(ref["pd"][metric]))
                tol = max(0.15 * abs(ref_mean), 0.05 * abs(pd_mean), 1e-9)
            d, lo, hi, df = welch_ci(x, y)
            if lo > -tol and hi < tol:
                v = "equivalent"
            elif lo <= 0.0 <= hi:
                v = "inconclusive"
            else:
                v = "fail"
            pm, plo, phi = paired_ci(x, y)
            rows[f"{cond}/{metric}"] = {"ref_mean": ref_mean, "test_mean": float(x.mean()), "Delta": d, "ci90": [lo, hi],
                                        "df": df, "delta": tol, "verdict": v, "paired": {"mean": pm, "ci90": [plo, phi]},
                                        "identical_per_network": bool(np.array_equal(x, y))}
            verdicts.append(v)
    overall = "PASS" if all(v == "equivalent" for v in verdicts) else ("FAIL" if "fail" in verdicts else "INCONCLUSIVE")
    return {"metrics": rows, "verdict": overall,
            "counts": {k: verdicts.count(k) for k in ("equivalent", "inconclusive", "fail")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sides", default="numba,jax64,jax32")
    ap.add_argument("--seed", type=int, default=SEED, help="base seed (2017: the float32 held-out set)")
    ap.add_argument("--candidate", choices=["alpha_peak_norm"], default=None,
                    help="run every side with this labelled candidate on (PARITY.md, its (c)-style check)")
    ap.add_argument("--out", default="c_stats", help="output name under runs/k16_parity/")
    args = ap.parse_args()
    extra = {f"candidate_{args.candidate}": True} if args.candidate else {}
    result = {"step": "c", "meta": meta(), "seed": args.seed, "candidate": args.candidate, "n": N, "transient_ms": TRANSIENT_MS, "duration_ms": DURATION_MS,
              "sides": {}, "judged": {}}
    for side in args.sides.split(","):
        result["sides"][side] = run_side(side, args.seed, extra)
        print(f"{side}: ran in {sum(result['sides'][side]['wall_s'].values()):.0f} s", flush=True)
        save(f"{args.out}_runs.json", result["sides"])  # the raw per-network metrics, as they finish
    ref = result["sides"]["numba"]["metrics"]
    for side in ("jax64", "jax32"):
        if side not in result["sides"]:
            continue
        j = judge(ref, result["sides"][side]["metrics"])
        result["judged"][side] = j
        print(f"\n(c) {side} vs numba: {j['verdict']}  {j['counts']}")
        for key, r in j["metrics"].items():
            print(f"  {key:28s} ref {r['ref_mean']:11.4g}  Delta {r['Delta']:+.3g}  CI [{r['ci90'][0]:+.3g}, {r['ci90'][1]:+.3g}]  "
                  f"delta {r['delta']:.3g}  {r['verdict']}")
    path = save(f"{args.out}.json", result)
    print(f"\n(c) verdicts: {({k: v['verdict'] for k, v in result['judged'].items()})}  ({path})")


if __name__ == "__main__":
    main()
