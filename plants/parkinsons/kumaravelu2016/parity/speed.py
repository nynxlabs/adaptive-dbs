"""Speed: network-seconds simulated per wall-second at batch 1, 16, 100 and 1000 (PD, no
stimulation), JAX float64 and float32 on the GPU against numba (`threads` 8, networks in parallel).
Numba warms up with a short step; JAX runs the full `--sim-ms` once (compiling every chunk length),
resets, and is timed on the second run.

    scruff --gpu timeout 3600 uv run --group gpu python -m plants.parkinsons.kumaravelu2016.parity.speed
"""
from __future__ import annotations

import argparse
import time

from .. import jaxnet  # noqa: F401  (first: it sets XLA flags before jax starts)

from ..network import build  # noqa: E402
from .common import meta, save  # noqa: E402

BACKENDS = {
    "numba": {"backend": "numba"},
    "jax_gpu_f64": {"backend": "jax", "jax_platform": "gpu", "dtype": "float64"},
    "jax_gpu_f32": {"backend": "jax", "jax_platform": "gpu", "dtype": "float32"},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,16,100,1000")
    ap.add_argument("--sim-ms", type=float, default=1000.0)
    ap.add_argument("--warmup-ms", type=float, default=20.0)
    args = ap.parse_args()
    import numba
    result = {"meta": meta(), "sim_ms": args.sim_ms, "numba_threads": min(8, numba.config.NUMBA_NUM_THREADS), "rows": []}
    for name, cfg in BACKENDS.items():
        for B in (int(x) for x in args.batches.split(",")):
            plant = build({**cfg, "state": "pd", "n_networks": B}, 2016)
            t = time.time()
            if cfg["backend"] == "jax":  # compile every chunk length the timed run uses, then start over
                plant.step(args.sim_ms)
                plant.reset()
            else:
                plant.step(args.warmup_ms)
            warm = time.time() - t
            t = time.time()
            plant.step(args.sim_ms)
            wall = time.time() - t
            row = {"backend": name, "batch": B, "net_s_per_wall_s": B * args.sim_ms / 1000.0 / wall, "wall_s": wall,
                   "warmup_wall_s": warm, "us_per_step": wall / (args.sim_ms / plant.dt) * 1e6}
            result["rows"].append(row)
            print(f"{name:12s} batch {B:5d}: {row['net_s_per_wall_s']:8.3f} network-s per wall-s "
                  f"({wall:.1f} s for {args.sim_ms / 1000:g} s; warm-up {warm:.1f} s)", flush=True)
            save("speed.json", result)
    print("\n| batch | " + " | ".join(BACKENDS) + " |\n|---|" + "---|" * len(BACKENDS))
    for B in sorted({r["batch"] for r in result["rows"]}):
        cells = [next((f"{r['net_s_per_wall_s']:.3g}" for r in result["rows"] if r["backend"] == n and r["batch"] == B), "-") for n in BACKENDS]
        print(f"| {B} | " + " | ".join(cells) + " |")
    print(f"\n({save('speed.json', result)})")


if __name__ == "__main__":
    main()
