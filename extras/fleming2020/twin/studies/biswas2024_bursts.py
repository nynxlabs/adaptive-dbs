# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Score the Biswas & An 2024 runs with beta in bursts (studies/README.md § Beta in bursts).

    twin/.venv/bin/python -I twin/studies/biswas2024_bursts.py --root <checkout> --out DIR --first <gap tests' out dir> [--json F]

Pairs each seed's burst-driven run with the gap tests' run at our usual settings (constant 0.245 nA). A
test of one setting: nothing is adopted.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import biswas2024 as bw  # noqa: E402

COMPARED = (("power_pct_pulse", "onoff_lif"), ("power_pct_pulse", "dual_lif"),
            ("mse_pct_rectified", "onoff_lif"), ("mse_pct_rectified", "dual_lif"),
            ("se_printed_uW_pulse", "open_loop"), ("se_printed_uW_pulse", "onoff_lif"), ("se_printed_uW_pulse", "dual_lif"))
REPORTED = (("mse_pct_rectified", "open_loop"), ("beta_mean_uV", "off"), ("beta_mean_uV", "open_loop"),
            ("amp_mean_mA", "onoff_lif"), ("amp_mean_mA", "dual_lif"),
            ("se_suppression_uW_pulse", "open_loop"), ("se_suppression_uW_pulse", "onoff_lif"), ("se_suppression_uW_pulse", "dual_lif"))
CHECKED = ("beta_mean_uV", "mse_signed", "mse_rectified", "power_uW_pulse")


def run_check(new, old, seeds):
    """The constant-drive copies (DBS off, open loop) against the gap tests' own, seed by seed."""
    out = {}
    for c in ("off", "open_loop"):
        d = [abs(new[(bw.FIRST_PASS, s)][c][m] - old[(bw.FIRST_PASS, s)][c][m]) for s in seeds for m in CHECKED]
        rel = max(abs(new[(bw.FIRST_PASS, s)][c]["beta_mean_uV"] / old[(bw.FIRST_PASS, s)][c]["beta_mean_uV"] - 1) for s in seeds)
        out[c] = dict(numbers=len(d), identical=sum(x == 0 for x in d), largest_beta_change=rel)
        print("run check, constant drive, %s: %d of %d numbers identical to the gap tests', largest mean-beta change %.2g %%%s" % (
            c, out[c]["identical"], len(d), 100 * rel, "" if out[c]["identical"] == len(d) else "  <-- DIFFERS: report it"))
    return out


def same_kind(out, first):
    """The two runs must be what the pairing assumes: one length, one precision, and ``bursts`` a burst drive."""
    meta = {}
    for d in (out, first):
        for path in glob.glob(os.path.join(d, "seeds*", "table.json")):
            with open(path) as fh:
                t = json.load(fh)
            meta.setdefault(d, set()).add((t["dtype"], t["duration_s"]))
            sets = {v["name"]: v["set"] for v in t["variants"]}
            if d == out and sets != {bw.FIRST_PASS: {}, "bursts": {"bursts": True}}:
                raise SystemExit("%s isn't the burst run this scores: %s" % (path, sets))
    if set(meta) != {out, first} or len(set.union(*meta.values())) != 1:
        raise SystemExit("the runs differ in precision or length: %s" % meta)


def main():
    ap = argparse.ArgumentParser()
    for f in ("--root", "--out", "--first"):
        ap.add_argument(f, required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    same_kind(a.out, a.first)
    new, old = bw.twin_measures(a.root, a.out), bw.twin_measures(a.root, a.first)
    seeds = sorted(s for v, s in new if v == "bursts")
    if seeds != sorted(s for v, s in old if v == bw.FIRST_PASS):
        raise SystemExit("the burst run and the first pass hold other seeds")
    run, fp = [new[("bursts", s)] for s in seeds], [old[(bw.FIRST_PASS, s)] for s in seeds]
    for ms in (run, fp):
        for m, c in COMPARED + REPORTED:
            if not np.isfinite(bw.column(ms, m, c)).all():
                raise SystemExit("non-finite %s for %s: a diverged copy, nothing scored" % (m, c))
    print("burst drive from the linked model's files, twin seeds %d-%d, signal = seed mod 10 + 1" % (seeds[0], seeds[-1]))
    check = run_check(new, old, seeds)
    rows = []
    print("%-24s %-10s %8s %16s %18s %8s %-7s %-6s %s" % ("number", "controller", "printed", "constant", "bursts", "diff", "matters", "closer", "hit"))
    for m, c in COMPARED + REPORTED:
        x, y = bw.column(fp, m, c), bw.column(run, m, c)
        paper = bw.printed(m, c) if (m, c) in COMPARED else (0.13 if (m, c) == REPORTED[0] else None)
        r = dict(metric=m, controller=c, printed=paper, first=x.mean(), first_sd=x.std(ddof=1), mean=y.mean(), sd=y.std(ddof=1), values=list(y))
        if paper is not None:
            j = bw.gap_judge(m, c, x, y, float(x.std(ddof=1)), paper)
            d = abs(r["mean"] - paper)
            r.update(matters=j["matters"], closer=j["closer"], hit=bool(d <= r["sd"]), near=bool(d <= 2 * r["sd"]))
        print("%-24s %-10s %8s %8.2f +- %-5.2f %9.2f +- %-6.2f %+8.2f %-7s %-6s %s" % (
            m, c, "-" if paper is None else paper, r["first"], r["first_sd"], r["mean"], r["sd"], r["mean"] - r["first"],
            *(("", "", "") if paper is None else ("yes" if r["matters"] else "no", "yes" if r["closer"] else "no",
                                                  "HIT" if r["hit"] else "near" if r["near"] else "-"))))
        rows.append(r)
    moved = [r for r in rows[:len(COMPARED)] if r["matters"]]
    print("of the %d numbers compared, %d matter and %d of those come closer" % (
        len(COMPARED), len(moved), sum(r["closer"] for r in moved)))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(seeds=seeds, rows=rows, run_check=check), fh, indent=1, default=float)


if __name__ == "__main__":
    main()
