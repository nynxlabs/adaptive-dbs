# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Beta over other bands in the finished burst and slow-change studies. Unplanned: done after their results.

    twin/.venv/bin/python -I twin/studies/clinical_band.py bursts --root <checkout> --out DIR
    twin/.venv/bin/python -I twin/studies/clinical_band.py slow   --root <checkout> --out DIR

The circuit's own reading covers 21-29 Hz. At the drive's low level the beta peak sits lower, partly outside it. This
reads the saved LFPs again: a zero-phase 4th-order Butterworth band-pass, rectified and averaged over the scored
seconds, with each study's own intervals. 21-29 Hz is a check of the method against the circuit's reading.
Writes ``DIR/band.json``.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clinical_bursts as bursts  # noqa: E402
import clinical_rules as base  # noqa: E402
import clinical_slow  # noqa: E402

FS, SLOW_SEEDS = 2000, clinical_slow.SCORED["seeds"]


def levels(recs, up, scored_s, band):
    """{(condition, seed): mean rectified LFP in ``band``: (all scored seconds, drive up, drive down)}."""
    from scipy.signal import butter, sosfiltfilt
    sos, out = butter(4, band, btype="bandpass", fs=FS, output="sos"), {}
    for (c, s), r in recs.items():
        n = len(r["pre_lfp"])
        y = np.abs(sosfiltfilt(sos, np.concatenate([r["pre_lfp"], r["lfp"]]))[n:])
        t = np.arange(len(y)) / FS
        keep = (t >= scored_s[0]) & (t < scored_s[1])
        out[c, s] = [float(y[keep & m].mean()) for m in (np.ones_like(keep), up[s], ~up[s])]
    return out


def read_again(recs, up, scored_s, rules, rivals, interval, bands):
    """Every band's answer. ``up``: {seed: bool per LFP sample}; ``interval``: {seed: value} -> the study's interval."""
    seeds, parts, out = sorted(up), ("whole", "high", "low"), {}
    for lo, hi in bands:
        level = levels(recs, up, scored_s, (lo, hi))
        supp = {k: [100 * (1 - a / b) for a, b in zip(v, level["off", k[1]], strict=True)] for k, v in level.items()}
        out["%d-%d" % (lo, hi)] = {
            "off_high_over_low": interval({s: level["off", s][1] / level["off", s][2] for s in seeds}),
            **{"%s minus %s" % (r, v): {p: interval({s: supp[r, s][i] - supp["%s_%s" % (v, r), s][i] for s in seeds})
                                        for i, p in enumerate(parts)} for r in rules for v in rivals}}
    return out


def burst_study(n):
    """({seed: drive up?} per LFP sample, scored seconds, interval, bands) of the burst study."""
    from adapters.scenarios import clinical_bursts as cb
    seeds = bursts.SCORED["seeds"]
    signal, at = bursts.signal_of(seeds), bursts.SS_MS + 2020.0 + 1000.0 * np.arange(n) / FS
    up = {s: v[np.searchsorted(t, at + 1e-6, side="right") - 1] > base.HIGH_NA - 0.01
          for s, (t, v) in bursts.drives(seeds, bursts.SCORED["duration_s"]).items()}

    def interval(x):
        from adapters.scenarios.clinical_rules import _ci
        d = np.array([np.mean([x[s] for s in seeds if signal[s] == g]) for g in sorted(set(signal.values()))])
        return {**_ci(d), **_ci(d, cb.LEVEL)}
    return up, cb.SCORED_S, interval, ((13, 35), (21, 29))


def slow_study(n):
    """The same for the slow-change study."""
    from adapters.scenarios import clinical_slow as cs
    start = cs.starts(SLOW_SEEDS)
    block, t = cs.blocks(SLOW_SEEDS), np.arange(n) / FS
    return ({s: cs.is_high(g, t) for s, g in start.items()}, cs.SCORED_S, lambda x: cs.blocked_ci(x, block),
            ((13, 35), (13, 21), (21, 29)))


STUDIES = {"bursts": burst_study, "slow": slow_study}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=tuple(STUDIES))
    ap.add_argument("--root", required=True, help="the checkout with adapters/ and controllers/")
    ap.add_argument("--out", required=True, help="the finished study's folder, with rules.npz and match.npz")
    a = ap.parse_args(argv)
    sys.path[:0] = [os.path.abspath(a.root), base.TWIN_DIR]
    from adapters.scenarios import clinical_bursts as cb
    recs = {**base.records(a, "rules"), **base.records(a, "match")}
    recs = {k: r for k, r in recs.items() if k[0] in cb.LABELS}
    up, scored_s, interval, bands = STUDIES[a.study](len(next(iter(recs.values()))["lfp"]))
    res = read_again(recs, up, scored_s, cb.MAIN_RULES, cb.RIVALS, interval, bands)
    base.write(a, "band", res)
    ci = "ci%.3g" % (100 * cb.LEVEL)
    for band, v in res.items():
        print("%s Hz: DBS-off beta %.2f times higher while the drive is up" % (band, v["off_high_over_low"]["mean"]))
        for k, parts in v.items():
            if k != "off_high_over_low":
                print("  %-22s" % k, "  ".join("%s %+.1f [%+.1f, %+.1f]" % (p, d["mean"], *d[ci]) for p, d in parts.items()))


if __name__ == "__main__":
    main()
