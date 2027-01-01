# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Table 2 of the self-tuning paper with Eq. 10's error half-wave rectified, from the stored first-pass runs.

    twin/.venv/bin/python twin/studies/half_wave.py --runs <twin/runs> [--json OUT]

A second score beside the signed one, never instead of it (README.md § Table 2 results). No simulation. Same
runs, steps, DBS-off references and powers as the signed score; only the error differs:
max((x1 - target) / target, 0) instead of (x1 - target) / target.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

PAPER = {"s1": {"self_tuning": (7.9, 11.0), "p7": (20.6, 6.9), "p10": (14.9, 9.3), "p26": (18.9, 28.2)},
         "s2": {"self_tuning": (8.6, 17.9), "p10": (26.6, 6.6), "p40": (5.0, 34.8)},
         "s3": {"self_tuning": (6.5, 11.2), "p10": (23.0, 6.2), "p40": (4.0, 27.7)}}
SEEDS, N, DT = range(16), 6500, 0.02
FORMS = ("half-wave", "signed")


def target(sid):
    """The target (uV) at the end of each step: the signed score's convention."""
    t = (np.arange(N) + 1) * DT + 1e-9
    if sid != "s1":
        return np.full(N, 0.1)
    return np.select([t < 10, t < 40, t < 70, t < 100], [10.0, 0.2, 0.05, 0.15], 10.0)


def mean_sq(beta, tgt, form):
    e = (beta - tgt) / tgt
    return float(np.mean((np.maximum(e, 0.0) if form == "half-wave" else e) ** 2))


def load(runs):
    out = {}
    for path in sorted(glob.glob(os.path.join(runs, "table2-f64", "table2", "seeds*", "table.npz"))):
        with np.load(path) as z:
            labels, beta, amp, zk = z["labels"], z["beta_end"], z["amp"], z["z"]
        for i, label in enumerate(labels):
            sid, _, c, s = str(label).split("/")
            out[sid, c, int(s)] = (beta[i] * 1e3, float(np.mean(zk[i] * amp[i] ** 2) * 1e3 * 130 * 60e-6))
    return out


def gates(err, power):
    """The 13 checks, all on the order of the controllers, for one seed: {gate: bool}."""
    g = {"s1 self-tuning below %s" % c: err["s1", "self_tuning"] < err["s1", c] for c in ("p7", "p10", "p26")}
    g["s1 power order"] = power["s1", "p26"] > power["s1", "self_tuning"] > power["s1", "p10"] > power["s1", "p7"]
    for s in ("s2", "s3"):
        g[s + " self-tuning below p10"] = err[s, "self_tuning"] < err[s, "p10"]
        g[s + " p40 below p10"] = err[s, "p40"] < err[s, "p10"]
        g[s + " power order"] = power[s, "p40"] > power[s, "self_tuning"] > power[s, "p10"]
    for s in PAPER:
        g[s + " all reduce the error"] = max(err[s, c] for c in PAPER[s]) <= 100
    return g


def score(runs):
    r, cells = load(runs), [(s, c) for s in PAPER for c in PAPER[s]]
    power = {k: np.array([r[(*k, s)][1] for s in SEEDS]) for k in cells}
    out = {"power_uW": {"/".join(k): [float(v.mean()), float(v.std(ddof=1)), PAPER[k[0]][k[1]][1]] for k, v in power.items()}}
    for form in FORMS:
        err = {}
        for sid, c in cells:
            tgt, src = target(sid), "s1" if sid == "s3" else sid
            err[sid, c] = np.array([100 * mean_sq(r[sid, c, s][0], tgt, form) / mean_sq(r[src, "off", s][0], tgt, form) for s in SEEDS])
        passed = [gates({k: v[j] for k, v in err.items()}, {k: v[j] for k, v in power.items()}) for j in range(len(SEEDS))]
        ratio = {k: err[k].mean() / PAPER[k[0]][k[1]][0] for k in cells}
        out[form] = dict(error_pct={"/".join(k): [float(v.mean()), float(v.std(ddof=1)), PAPER[k[0]][k[1]][0]] for k, v in err.items()},
                         gates_per_seed=[int(sum(p.values())) for p in passed], gates=len(passed[0]),
                         errors_within_half_to_double=int(sum(0.5 <= x <= 2 for x in ratio.values())),
                         p26_above_p10_seeds=int(sum(err["s1", "p26"] > err["s1", "p10"])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    s = score(a.runs)
    print("scenario/controller   paper   half-wave (sd)   signed (sd)           power uW (sd)   paper")
    for k, (p, sd, pp) in s["power_uW"].items():
        h, g = s["half-wave"]["error_pct"][k], s["signed"]["error_pct"][k]
        print("%-20s  %5.1f   %5.1f (%.1f)       %5.1f (%.1f)            %5.1f (%.1f)    %5.1f" % (k, h[2], h[0], h[1], g[0], g[1], p, sd, pp))
    for f in FORMS:
        print("%-10s gates per seed %s of %d; errors within 0.5-2x of print %d of 10; P26's error above P10's on %d of 16 seeds" % (
            f, sorted(set(s[f]["gates_per_seed"])), s[f]["gates"], s[f]["errors_within_half_to_double"], s[f]["p26_above_p10_seeds"]))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(s, fh, indent=1)
            fh.write("\n")


if __name__ == "__main__":
    main()
