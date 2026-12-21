"""PARITY.md (b): the whole network, same seed, JAX float64 (CPU and GPU) against the NumPy reference.

One network (seed 2016, stream 0), 3 s from t = 0, in four conditions: healthy; PD; PD with 130 Hz
DBS; healthy with 1 Hz cortical pulses. Every spike is dumped.

- Divergence time t_div: the earliest spike, in any population, with no partner in the other run
  (same population and cell, |dt| <= 0.01 ms). No such spike: t_div = 3 s.
- Chaos floors: t_div between the NumPy reference and itself with GPe cell 0's voltage shifted by
  1e-10 mV and by 1e-6 mV at t = 0.
- Pass: in every condition, t_div(JAX, NumPy) >= t_div(NumPy, NumPy + 1e-6 mV). Reported against
  the 1e-10 mV floor too, with max |dv| over the window before t_div.

Amended, post-hoc (PARITY.md § Amendment, dec 20 2026): the floor adds t_div(numba, NumPy),
measured in the same run; pass when t_div(JAX, NumPy) >= 0.75 x t_div(numba, NumPy) in every
condition, CPU and GPU. The JSON carries verdict_preregistered and verdict_amended_posthoc.

    scruff --gpu timeout 3600 uv run --group gpu python -m plants.parkinsons.kumaravelu2016.parity.b_network
"""
from __future__ import annotations

import argparse
import time

from .. import jaxnet  # noqa: F401  (first: it sets XLA flags before jax starts)

import numpy as np  # noqa: E402

from ..network import build  # noqa: E402
from ..params import POPULATIONS  # noqa: E402
from .common import meta, save  # noqa: E402

SEED = 2016
DUR_MS = 3000.0
DT = 0.01
MATCH_MS = 0.01 + 1e-9  # |dt| <= 0.01 ms (one step), with room for float stamps
FLOORS = (1e-10, 1e-6)
CONDITIONS = {
    "healthy": ({"state": "healthy"}, None),
    "pd": ({"state": "pd"}, None),
    "pd_dbs130": ({"state": "pd"}, {"dbs": {"freq_hz": 130.0}}),
    "healthy_ctx1hz": ({"state": "healthy"}, {"ctx": {"freq_hz": 1.0}}),
}


def run(cfg: dict, backend: dict, stim, shift_mv: float = 0.0, record: bool = False) -> dict:
    plant = build({**cfg, **backend, "n_networks": 1, "record_v": record, "record_every_ms": DT}, SEED)
    if shift_mv:
        plant.st["gp"]["v"][0, 0] += shift_mv  # GPe cell 0 (the gp group holds GPe 0-9, then GPi)
    t0 = time.time()
    out = plant.step(DUR_MS, stim)
    res = {"spikes": {p: (out["spikes"][p]["t"], out["spikes"][p]["cell"]) for p in POPULATIONS},
           "wall_s": time.time() - t0}
    if record:
        res["v"] = np.concatenate([out["v"][p][:, 0, :] for p in POPULATIONS], axis=1)  # (n, 80), t = (k+1) dt
    return res


def t_div(a: dict, b: dict) -> tuple[float, dict | None]:
    """Earliest spike of either run with no partner (same population and cell, |dt| <= 0.01 ms)."""
    best, where = DUR_MS, None
    for p in POPULATIONS:
        for x, y, side in ((a["spikes"][p], b["spikes"][p], "first"), (b["spikes"][p], a["spikes"][p], "second")):
            for cell in range(10):
                tx = np.sort(x[0][x[1] == cell])
                ty = np.sort(y[0][y[1] == cell])
                if tx.size == 0:
                    continue
                if ty.size == 0:
                    miss = tx
                else:
                    i = np.searchsorted(ty, tx)
                    left, right = ty[np.clip(i - 1, 0, ty.size - 1)], ty[np.clip(i, 0, ty.size - 1)]
                    miss = tx[np.minimum(np.abs(tx - left), np.abs(tx - right)) > MATCH_MS]
                if miss.size and miss[0] < best:
                    best, where = float(miss[0]), {"pop": p, "cell": cell, "t_ms": float(miss[0]), "unmatched_in": side}
    return best, where


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platforms", default="cpu,gpu", help="JAX devices to judge (cpu, gpu)")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    args = ap.parse_args()
    platforms = [p for p in args.platforms.split(",") if p]
    result = {"step": "b", "meta": meta(), "seed": SEED, "duration_ms": DUR_MS, "match_ms": 0.01,
              "floors_mV": list(FLOORS), "conditions": {}}
    t_start = time.time()
    for name in args.conditions.split(","):
        cfg, stim = CONDITIONS[name]
        ref = run(cfg, {"backend": "numpy"}, stim, record=True)
        r = {"n_spikes_ref": {p: int(ref["spikes"][p][0].size) for p in POPULATIONS}, "numpy_wall_s": ref["wall_s"], "floors": {}, "jax": {}}
        for eps in FLOORS:
            fl = run(cfg, {"backend": "numpy"}, stim, shift_mv=eps)
            td, where = t_div(ref, fl)
            r["floors"][f"{eps:g}"] = {"t_div_ms": td, "first_unmatched": where}
        nb = run(cfg, {"backend": "numba"}, stim)
        td_nb, where_nb = t_div(ref, nb)
        r["floors"]["numba_vs_numpy"] = {"t_div_ms": td_nb, "first_unmatched": where_nb}
        floor6 = r["floors"]["1e-06"]["t_div_ms"]
        floor10 = r["floors"]["1e-10"]["t_div_ms"]
        for plat in platforms:
            jx = run(cfg, {"backend": "jax", "jax_platform": plat}, stim, record=True)
            td, where = t_div(ref, jx)
            tt = (np.arange(ref["v"].shape[0]) + 1) * DT
            before = tt < td
            r["jax"][plat] = {"t_div_ms": td, "first_unmatched": where, "wall_s": jx["wall_s"],
                              "max_dv_before_t_div": float(np.abs(ref["v"][before] - jx["v"][before]).max()) if before.any() else None,
                              "ge_floor_1e-6": td >= floor6, "ge_floor_1e-10": td >= floor10,
                              "ge_0.75_numba_posthoc": td >= 0.75 * td_nb,
                              "n_spikes": {p: int(jx["spikes"][p][0].size) for p in POPULATIONS}}
            print(f"{name:15s} {plat}: t_div {td:7.2f} ms  (floors: 1e-10 -> {floor10:7.2f}, 1e-6 -> {floor6:7.2f})  "
                  f"max|dv| before t_div {r['jax'][plat]['max_dv_before_t_div']:.2e}  "
                  f"{'PASS' if td >= floor6 else 'FAIL'}  | numba vs NumPy {td_nb:7.2f} -> post-hoc "
                  f"{'PASS' if td >= 0.75 * td_nb else 'FAIL'}  first unmatched {where}", flush=True)
        result["conditions"][name] = r
        save("b_network.json", result)
    verdict, posthoc = {}, {}
    for plat in platforms:
        ok = all(c["jax"][plat]["ge_floor_1e-6"] for c in result["conditions"].values())
        verdict[plat] = "PASS" if ok else "FAIL"
        ok = all(c["jax"][plat]["ge_0.75_numba_posthoc"] for c in result["conditions"].values())
        posthoc[plat] = "PASS" if ok else "FAIL"
    result["verdict"] = result["verdict_preregistered"] = verdict
    result["verdict_amended_posthoc"] = posthoc
    result["runtime_s"] = round(time.time() - t_start, 1)
    path = save("b_network.json", result)
    print(f"\n(b) pre-registered {verdict}; amended post-hoc {posthoc}  ({path})")


if __name__ == "__main__":
    main()
