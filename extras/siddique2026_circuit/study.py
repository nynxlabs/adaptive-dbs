"""The planned runs, in order, with the plan's stop rule: `python -m extras.siddique2026_circuit.study [out folder]`.

1. typical corner at 0.26 and 0.20 V; if 0.26 V isn't steady: DC checks, the same points with finer steps, stop
2. numerics: half the step, a ten times tighter tolerance
3. the V_RF grid at 10 nA, and the current at 0.26 V
4. five corners at 27 and 37 C
5. our other choices, one at a time
6. after the fact: what current, and what V_RF, would give 150 Hz

Writes results.json (every setting and number) and, if it fires steadily, cycle.npz (one interval, circuit and model).
"""
from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .circuit import SAVE, Setup, _mos, describe, netlist, run_deck
from .measure import compare, crossings, cycle, measure, model_cycle

GRID = (0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.437)
CURRENTS_NA = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
ALTERNATIVES = {"M3 body to its source": {"m3_body": "vcomp"}, "M10 body to SOUT": {"m10_body": "sout"},
                "zero drain/source areas": {"diffusion_um": 0.0}, "100 fF on SOUT": {"c_load": 100e-15},
                "gmin 1e-12 S": {"gmin": 1e-12}}
TARGET_HZ = 150.0
WORKERS = 4


def dc_checks(s: Setup) -> dict:
    """Without the loop: the VMEM that flips SOUT, and the currents of M1 and M7."""
    # M10 out too: with VREFN held at 0 it would load SOUT
    t = run_deck(netlist(s, extra="Vforce vmem 0 0\nVoff vrefn 0 0", drop=("Isyn", "Cmem", "Crf", "M10")),
                 "dc Vforce 0 1.8 0.002", "v(vmem) v(vcomp) v(n1) v(sout)")
    flip = crossings(t["v(vmem)"], t["v(sout)"], s.v_dd / 2, True)
    # one transistor each, its drain forced
    others = tuple(f"M{k}" for k in range(1, 11))
    m1 = run_deck(netlist(s, extra="Vd vmem 0 0", drop=("Isyn", "Cmem", "Crf", *(m for m in others if m != "M1"))),
                  "dc Vd 0 1.8 0.01", "v(vmem) i(vd)")
    i1 = np.interp([0.1, 0.5, 1.0, 1.45], m1["v(vmem)"], -m1["i(vd)"])
    # M7 once per V_RF, all in one deck: each copy has its own gate source and a 0 V drain ammeter
    copies = [f"Vg{k} g{k} 0 {v}\nVa{k} drain a{k} 0\n" + _mos("M7", s).replace("XM7 vrefn vrf", f"XM7{k} a{k} g{k}")
              for k, v in enumerate(GRID)]
    r = run_deck(netlist(s, extra="Vd drain 0 0\n" + "\n".join(copies), drop=("Isyn", "Cmem", "Crf", *others)),
                 "dc Vd 0 1.8 0.01", "v(drain) " + " ".join(f"i(va{k})" for k in range(len(GRID))))
    m7 = {f"{v:g}": float(np.interp(1.0, r["v(drain)"], r[f"i(va{k})"])) for k, v in enumerate(GRID)}
    op = run_deck(netlist(s), "op", SAVE)
    return {"vmem_flip_V": float(flip[0]) if len(flip) else None,
            "m1_current_A": {"0.1 V": float(i1[0]), "0.5 V": float(i1[1]), "1.0 V": float(i1[2]), "1.45 V": float(i1[3])},
            "m7_current_at_1V_A": m7,
            "closed_loop_operating_point": {k: float(v[0]) for k, v in op.items()}}


def solve(x, y, target: float, log_x: bool) -> float | None:
    """Where y crosses the target, by interpolation of log y (after the fact only)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = y > 0
    x, ly = (np.log(x[keep]) if log_x else x[keep]), np.log(y[keep])
    for a, b, p, q in zip(x, x[1:], ly, ly[1:]):
        if (p - np.log(target)) * (q - np.log(target)) <= 0 and p != q:
            r = a + (np.log(target) - p) / (q - p) * (b - a)
            return float(np.exp(r) if log_x else r)
    return None


def main(out_dir: str = "runs/siddique2026/circuit") -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cycle.npz").unlink(missing_ok=True)      # an earlier run's interval
    git = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
    res: dict = {"code": git, "setup": describe(Setup()), "stopped": "unfinished"}

    def write() -> None:
        (out / "results.json").write_text(json.dumps(res, indent=1))

    def save(stopped: str | None = None) -> int:
        res["stopped"] = stopped
        write()
        print("STOPPED: " + stopped if stopped else "all steps ran", "->", out / "results.json", flush=True)
        return 2 if stopped else 0

    pool = ThreadPoolExecutor(WORKERS)

    def many(name: str, setups: dict) -> dict:
        got = {k: m for k, (m, _) in zip(setups, pool.map(measure, setups.values()))}
        for k, m in got.items():
            print(f"  {k}: {m['outcome']}, {m['rate_hz']:.2f} Hz", flush=True)
        res[name] = got
        write()
        return got

    base = Setup()
    print("1. typical corner", flush=True)
    first, second, dc = pool.submit(measure, base), pool.submit(measure, replace(base, v_rf=0.20)), pool.submit(dc_checks, base)
    (m, tr), (res["low"], _), res["dc"] = first.result(), second.result(), dc.result()
    res["point"] = m
    print(json.dumps({"0.26": m, "0.20": res["low"], "dc": res["dc"]}, indent=1), flush=True)
    write()
    if m["outcome"] != "steady":
        # is the outcome real? the same two points, 5 times finer
        many("finer", {f"{v:.2f} V, step {step:g}, reltol {tol:g}": replace(base, v_rf=v, max_step=step, reltol=tol, t_stop=0.1)
                       for v in (0.20, 0.26) for step, tol in ((2e-7, 1e-6),)})
        return save(f"at 0.26 V, 10 nA the typical corner is '{m['outcome']}', not steady")

    print("2. numerics", flush=True)
    for step, tol in ((5e-7, 1e-6), (2e-7, 1e-7)):
        finer = replace(base, max_step=step, reltol=tol)
        m2, tr2 = measure(finer)
        shift = abs(m2["rate_hz"] / m["rate_hz"] - 1)
        res.setdefault("numerics", []).append({"max_step": step, "reltol": tol, "rate_hz": m2["rate_hz"], "shift": shift})
        print(f"  step {step:g}, reltol {tol:g}: {m2['outcome']}, {m2['rate_hz']:.3f} Hz, moved {shift:.2%}", flush=True)
        if m2["outcome"] != "steady":
            return save("firing isn't steady with a finer step")
        if shift < 0.01:
            break
        base, m, tr = finer, m2, tr2
    else:
        return save("the rate still moves by 1 % or more with a finer step")
    res["point"], res["compare"] = m, compare(tr, base)
    res["used"] = {"max_step": base.max_step, "reltol": base.reltol}
    np.savez_compressed(out / "cycle.npz", **{f"circuit_{k}": v for k, v in cycle(tr, base).items()},
                        **{f"model_{k}": v for k, v in (model_cycle(base) or {}).items()})
    write()

    sweeps(base, res, many)
    return save()


def sweeps(base: Setup, res: dict, many) -> None:
    """Steps 3-6, exactly the plan's lists. `many(name, setups)` runs a batch and files it in `res`."""
    print("3. V_RF and current", flush=True)
    many("v_rf", {f"{v:g}": replace(base, v_rf=v) for v in GRID})
    many("i_syn", {f"{i:g}": replace(base, i_syn=i * 1e-9) for i in CURRENTS_NA})
    print("4. corners", flush=True)
    many("corners", {f"{c} {t:g}C {v:.2f}V": replace(base, corner=c, temp_c=t, v_rf=v)
                     for c in ("tt", "ss", "ff", "sf", "fs") for t in (27.0, 37.0) for v in (0.20, 0.26)})
    print("5. alternatives", flush=True)
    many("alternatives", {f"{k} {v:.2f}V": replace(base, v_rf=v, **kw) for k, kw in ALTERNATIVES.items() for v in (0.20, 0.26)})
    by_i, by_v = ([res[k][f"{x:g}"]["rate_hz"] for x in xs] for k, xs in (("i_syn", CURRENTS_NA), ("v_rf", GRID)))
    res["after_the_fact"] = {
        "i_syn_nA_for_150Hz_at_0.26V": solve(CURRENTS_NA, by_i, TARGET_HZ, True),
        "v_rf_for_150Hz_at_10nA": solve(GRID, by_v, TARGET_HZ, False),
        "v_rf_for_50Hz_at_10nA": solve(GRID, by_v, 50.0, False),
        "v_rf_for_250Hz_at_10nA": solve(GRID, by_v, 250.0, False)}
    print(json.dumps(res["after_the_fact"], indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
