"""Shared parts of the small circuits' parity runs (holgado2010/parity, detorakis2015/parity,
adapters/grado2018_parity.py for van Albada 2009): run metadata, result files, the one-ulp floor,
the pre-registered equivalence test and the speed loop.
The rules themselves are in each plant's PARITY.md."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SMOKE_NOTE = "SMOKE: wiring only, tiny and on used-up seeds. Not a result."


def meta(argv: list[str] | None = None) -> dict[str, Any]:
    """What produced a result: commit, versions, devices, time."""
    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=False).stdout.strip()

    import jax

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")), "args": argv,
            "python": platform.python_version(), "numpy": np.__version__, "jax": jax.__version__,
            "jax_devices": [str(d) for d in jax.devices()], "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def _clean(x):
    if isinstance(x, Mapping):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        x = x.item()
    return str(x) if isinstance(x, float) and not np.isfinite(x) else x


def save(plant: str, name: str, result: dict) -> Path:
    path = ROOT / "runs" / f"{plant}_parity" / f"{name}.json"   # gitignored
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(result), indent=1))
    return path


def parser(doc: str | None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["same-noise", "stats", "speed"])
    ap.add_argument("--extension", action="store_true", help="stats: the one pre-registered extension, on its own seeds")
    ap.add_argument("--smoke", action="store_true", help="a tiny CPU run that only shows the script works; never a result")
    return ap


# ------------------------------------------------------------------ (a) same noise
def nudge(a: np.ndarray, rng: np.random.Generator) -> None:
    """Move every value one ulp up or down, in place."""
    a[...] = np.nextafter(a, np.where(rng.random(a.shape) < 0.5, -np.inf, np.inf))


def same_noise_verdict(diff: float, floor: float) -> dict[str, Any]:
    """PARITY.md (a): the largest difference against max(1e-6, 10 x the one-ulp floor), in the
    plant's own unit (spk/s, or mV for van Albada 2009)."""
    bound = max(1e-6, 10.0 * floor)
    return {"max_abs_diff": diff, "floor": floor, "bound": bound, "pass": bool(diff <= bound)}


# ------------------------------------------------------------------ (b) statistics over seeds
def welch_ci(x: np.ndarray, y: np.ndarray, level: float = 0.90) -> tuple[float, float, float]:
    """mean(x) - mean(y) and its Welch interval; with no spread on either side, the point itself."""
    from scipy import stats

    d = float(x.mean() - y.mean())
    vx, vy = x.var(ddof=1) / x.size, y.var(ddof=1) / y.size
    if vx + vy == 0:
        return d, d, d
    df = (vx + vy) ** 2 / (vx**2 / (x.size - 1) + vy**2 / (y.size - 1))
    h = float(stats.t.ppf(0.5 + level / 2, df) * np.sqrt(vx + vy))
    return d, d - h, d + h


def judge(ref: dict, test: dict, margin: Callable[[str, float], float]) -> dict:
    """PARITY.md (b). ref and test: {condition: {metric: one value per lane}}; margin(metric, reference mean).
    equivalent: the whole interval inside +-margin; inconclusive: it crosses the margin and holds 0;
    fail: it crosses the margin without 0, or a value isn't finite."""
    rows = {}
    for cond, metrics in ref.items():
        for name, y in metrics.items():
            y, x = np.asarray(y, float), np.asarray(test[cond][name], float)
            m = margin(name, float(y.mean()))
            d, lo, hi = welch_ci(x, y)
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                v = "fail"
            elif -m < lo and hi < m:
                v = "equivalent"
            else:
                v = "inconclusive" if lo <= 0.0 <= hi else "fail"
            rows[f"{cond}/{name}"] = {"ref_mean": float(y.mean()), "test_mean": float(x.mean()), "ref_sd": float(y.std(ddof=1)),
                                      "delta": d, "ci90": [lo, hi], "margin": m, "verdict": v}
    got = [r["verdict"] for r in rows.values()]
    overall = "FAIL" if "fail" in got else "INCONCLUSIVE" if "inconclusive" in got else "PASS"
    return {"verdict": overall, "counts": {k: got.count(k) for k in ("equivalent", "inconclusive", "fail")}, "metrics": rows}


def print_judgment(side: str, j: dict) -> None:
    print(f"\n(b) {side} against NumPy: {j['verdict']} {j['counts']}")
    for key, r in j["metrics"].items():
        print(f"  {key:26s} ref {r['ref_mean']:9.4g}  delta {r['delta']:+.3g}  CI [{r['ci90'][0]:+.3g}, {r['ci90'][1]:+.3g}]"
              f"  margin {r['margin']:.3g}  {r['verdict']}")


# ------------------------------------------------------------------ (c) speed
def speed(cases: dict[str, tuple[Callable[[int], Callable[[], Any]], list[int]]], sim_s: float,
          on_row: Callable[[list[dict]], Any]) -> list[dict]:
    """cases: {name: (make(batch) -> run(), batches)}. Each run() is called twice: the first warms up
    (and compiles), the second is timed. run() must bring its result back to the host."""
    rows: list[dict] = []
    for name, (make, batches) in cases.items():
        for B in batches:
            run = make(B)
            t0 = time.perf_counter()
            run()
            t1 = time.perf_counter()
            run()
            t2 = time.perf_counter()
            rows.append({"case": name, "batch": B, "lane_s_per_wall_s": B * sim_s / (t2 - t1), "wall_s": t2 - t1,
                         "first_wall_s": t1 - t0, "sim_s": sim_s})
            print(f"{name:28s} batch {B:6d}: {rows[-1]['lane_s_per_wall_s']:10.4g} simulated lane-s per wall-s "
                  f"({t2 - t1:.2f} s; first call {t1 - t0:.2f} s)", flush=True)
            on_row(rows)
    return rows
