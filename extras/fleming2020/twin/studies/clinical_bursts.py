# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The clinical adaptive-DBS rules on the twin while beta comes in bursts (adapters/scenarios/clinical_bursts.py).

    P=twin/.venv/bin/python; S=twin/studies/clinical_bursts.py; O="--root <checkout> --out DIR"
    $P -I $S calibrate $O    # seeds 470-479, 12 s: off, Vmin, Vmax
    $P -I $S ladder    $O    # the same seeds: Little's threshold, 8 levels
    $P -I $S refine    $O    # 5 finer ones around 50% time on
    $P -I $S rules     $O    # seeds 480-499, 30 s: off and the rules, frozen
    $P -I $S match     $O    # the same seeds: each rule's constant of the same power, and its blind replay
    $P -I $S score     $O    # once, at the end
    $P -I $S smoke / smoke-check   $O    # wiring, stop-and-go-on and speed; clinical_bursts_queue.sh

The cortical drive plays the linked model's shipped burst signals (``burst_schedule``: 0.245 nA in
a burst, 0.225 nA for 300 ms between two; seed s gets signal s mod 10 + 1). They last 31 s from the first
controller call, so a run is 30 s. A replay comes from the next seed, so always from another signal.

The rules, their calibration and the stepping are those of ``clinical_rules.py``, saving every 10 minutes and
going on after a stop with the same command. Calibration runs under bursts too: a clinician would set the
rules on the beta the patient has.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clinical_rules as base  # noqa: E402

CALIBRATION = dict(seeds=list(range(470, 480)), duration_s=12.0)
SCORED = dict(seeds=list(range(480, 500)), duration_s=30.0)
SMOKE = dict(seeds=list(range(900, 920)), duration_s=1.2, ss_ms=20.0)
# about what the steady-beta study's calibration gave (seeds 400-407); used by the smoke run only
SMOKE_CALIBRATION = dict(centre_hz=26.0, beta_off=3.2e-4, beta_at_min=2.5e-4, beta_at_max=1.2e-6)
READ_MID_S = 0.15       # a beta reading covers 200 to 100 ms before it
LIMIT_H = 7.0           # the full run only starts if the smoke run points to this many GPU-hours or less
STEPS = ("calibrate", "ladder", "refine", "rules", "match")


# The linked model ships ten burst signals: burst_times_<k>.txt in ms, and burst_level_<k>.txt, which is scaled by
# 0.02 nA and added to the drive.
N_SIGNALS, SCALE_NA, SS_MS = 10, 0.02, 6000.0


def burst_signal(seed):
    return seed % N_SIGNALS + 1


def burst_schedule(k, base_nA, end_ms):
    """(times_ms, values_nA) of shipped signal ``k`` on ``base_nA``; the base holds until its first time."""
    from fleming_twin import network
    t, level = (np.loadtxt(os.path.join(network.UPSTREAM, "burst_%s_%d.txt" % (what, k)), delimiter=",")
                for what in ("times", "level"))
    if t.shape != level.shape or np.any(np.diff(t) <= 0) or not set(np.unique(level)) <= {-1.0, 0.0} or t[-1] < end_ms:
        raise SystemExit("burst signal %d isn't what this runner expects (or ends before %g ms)" % (k, end_ms))
    return np.concatenate([[0.0], t]), base_nA + SCALE_NA * np.concatenate([[0.0], level])


def signal_of(seeds):
    return {s: burst_signal(s) for s in seeds}


def drives(seeds, duration_s, ss_ms=6000.0):
    """{seed: (times_ms, values_nA)}. A shorter steady state (wiring only) starts the signals that much earlier."""
    from fleming_twin import dbs
    early = SS_MS - ss_ms
    end = SS_MS + dbs.ONSET_AFTER_SS_MS + 1000.0 * duration_s
    out = {}
    for s in seeds:
        t, v = burst_schedule(burst_signal(s), base.HIGH_NA, end)
        t = np.concatenate([[0.0], t[1:] - early])
        out[s] = (t, v)
    return out


def drive_high(seeds, duration_s):
    """{seed: bool per call}: was the drive up in the middle of what the reading saved with that call covers?
    The reading saved with call k comes at call k + 1."""
    from fleming_twin import dbs
    n = int(round(duration_s / 0.02))
    at = 6000.0 + dbs.ONSET_AFTER_SS_MS + 1000.0 * ((np.arange(n) + 1) * 0.02 - READ_MID_S)
    return {s: v[np.searchsorted(t, at + 1e-6, side="right") - 1] > base.HIGH_NA - 0.01
            for s, (t, v) in drives(seeds, duration_s).items()}


def pulse_weights(n):
    """How much of each call's pulses the plant plays: its unit samples on the 0.01 ms grid."""
    from fleming_twin import dbs
    train = dbs.PulseTrain(6000.0)
    seg = [train.segment(k) for k in range(n)]
    return np.array([0.0 if s is None else float(np.sum(s[1])) for s in seg])


def run(a, cr, name, make, seeds, duration_s, extra=None):
    """Simulate {condition: seed -> controller} on ``seeds`` and save step ``name``."""
    root_commit = base.git(a.root, "rev-parse", "HEAD")
    copies = [(c, s) for c in make for s in seeds]
    # the finished steps before this one; never this step's own half-written files, or a crash couldn't go on
    before = [f + e for f in (STEPS[:STEPS.index(name)] if name in STEPS else ()) for e in (".json", ".npz")]
    used = {f: base.sha256(os.path.join(a.out, f)) for f in before if os.path.exists(os.path.join(a.out, f))}
    a.duration_s = duration_s
    key = dict(name="bursts-" + name, copies=["%s/%d" % x for x in copies], duration_s=duration_s, dtype=a.dtype,
               ss_ms=a.ss_ms, settings=json.loads(json.dumps(cr.CLINICAL_DEFAULTS)), root_commit=root_commit,
               study=base.sha256(os.path.abspath(__file__)), inputs=used)
    recs, info, finished = base.simulate(a, cr, [(s, make[c](s)) for c, s in copies], key,
                                         drives(seeds, duration_s, a.ss_ms))
    meta = dict(step=name, seeds=list(seeds), duration_s=duration_s, dtype=a.dtype, ss_ms=a.ss_ms,
                settings=dict(cr.CLINICAL_DEFAULTS), root_commit=root_commit, copies=len(copies),
                root_dirty=bool(base.git(a.root, "status", "--porcelain")), **(extra or {}), **info)
    by = {c: [recs[i] for i, (d, _) in enumerate(copies) if d == c] for c in make}
    return ["%s/%d" % x for x in copies], recs, meta, by, finished


def check_calibration(cal):
    if not cal["beta_at_max"] < cal["beta_at_min"]:
        raise SystemExit("stop: beta at Vmax isn't below beta at Vmin, so the dual threshold can't be set")


def calibration_step(a, cr):
    d, step = cr.CLINICAL_DEFAULTS, a.step
    coarse = None
    if step == "calibrate":
        make = {c: (lambda s, amp=amp: cr.Constant(amp, d["control_period_s"]))
                for c, amp in (("off", 0.0), ("vmin", d["amp_min_mA"]), ("vmax", d["amp_max_mA"]))}
    else:
        cal = base.read(a, "calibrate")["calibration"]
        levels = d["ladder"]
        if step == "refine":
            coarse = base.read(a, "ladder")
            levels = cr.refine(dict(coarse["time_on"]))
            if not levels:   # nothing on the other side of 50%: the ladder's choice stands
                base.write(a, "refine", dict(step="refine", seeds=coarse["seeds"], chosen=coarse["chosen"], time_on=[],
                                             root_commit=coarse["root_commit"], root_dirty=coarse["root_dirty"],
                                             wall_s=0.0, note="no bracket"))
                print("no finer pass: 50% isn't between two steps")
                return
        make = {repr(m): (lambda s, m=m: cr.ladder(cal, [m])[m]) for m in levels}
    names, recs, meta, by, finished = run(a, cr, step, make, **CALIBRATION)
    if step == "calibrate":
        meta["calibration"] = cr.calibrate(by["off"], by["vmin"], by["vmax"])
        show = meta["calibration"]
    else:
        meta["time_on"] = [[float(c), [cr.time_on(r, d["calibration_settle_s"]) for r in v]] for c, v in by.items()]
        both = meta["time_on"] + (coarse["time_on"] if coarse else [])
        show = meta["chosen"] = cr.choose_threshold(dict(both))
    base.save(a, step, names, recs, meta)
    finished()
    print(json.dumps(show, indent=1))
    if step == "calibrate":
        check_calibration(show)


def rules_of(cr, cal, multiple):
    """{rule: seed -> a new controller}."""
    return {r: (lambda s, r=r: cr.make_rules(cal, multiple)[r]) for r in cr.MAIN_RULES}


def rivals_of(cr, cb, amplitudes, seeds, pulses):
    """{condition: seed -> controller}, and the constants in mA. ``amplitudes``: {(rule, seed): trace}."""
    after, dt = cr.next_seed(seeds), cb.PERIOD_S
    level = {r: {s: cb.matched_mA(amplitudes[r, s], pulses) for s in seeds} for r in cr.MAIN_RULES}
    make = {}
    for r in cr.MAIN_RULES:
        make["constant_" + r] = lambda s, r=r: cr.Constant(level[r][s], dt)
        make["replay_" + r] = lambda s, r=r: cr.Replay(amplitudes[r, after[s]], dt)
    return make, level, after


def scored_step(a, cr, cb):
    if a.step == "rules":
        cal, multiple = base.read(a, "calibrate")["calibration"], base.read(a, "refine")["chosen"]["multiple"]
        make = {"off": lambda s: cr.Constant(0.0, cb.PERIOD_S), **rules_of(cr, cal, multiple)}
        extra = dict(calibration=cal, multiple=multiple)
    else:
        base.read(a, "rules")
        amps = {k: r["amplitude"] for k, r in base.records(a, "rules").items()}
        make, level, after = rivals_of(cr, cb, amps, SCORED["seeds"], pulse_weights(len(amps["off", SCORED["seeds"][0]])))
        extra = dict(constants_mA={r: {str(s): v for s, v in x.items()} for r, x in level.items()},
                     source={str(k): v for k, v in after.items()})
    names, recs, meta, _, finished = run(a, cr, a.step, make, extra=extra, **SCORED)
    base.save(a, a.step, names, recs, meta)
    finished()
    print("%s: %d copies, %.0f s" % (a.step, len(names), meta["wall_s"]))


def score(a, cr, cb):
    """Every check first, then the score; it's written once."""
    metas = {s: base.read(a, s) for s in STEPS}
    if len({m["root_commit"] for m in metas.values()}) != 1 or any(m["root_dirty"] for m in metas.values()) \
            or base.git(a.root, "status", "--porcelain"):
        raise SystemExit("the steps didn't all run from one clean commit")
    recs = {**base.records(a, "rules"), **base.records(a, "match")}
    seeds, pulses = SCORED["seeds"], pulse_weights(int(round(SCORED["duration_s"] / cb.PERIOD_S)))
    first = recs["off", seeds[0]]
    if len(first["amplitude"]) != len(pulses):
        raise SystemExit("the runs aren't %g s long" % SCORED["duration_s"])
    worst = max(float(np.abs(r["pre_lfp"] - recs["off", s]["pre_lfp"]).max() / np.abs(recs["off", s]["pre_lfp"]).max())
                for (_, s), r in recs.items())
    if worst > 1e-3:   # as base.lead_in
        raise SystemExit("copies of a seed differ before the first call (up to %.2g of the peak)" % worst)
    after = cr.next_seed(seeds)
    for r in cr.MAIN_RULES:
        for s in seeds:
            if not np.array_equal(recs["replay_" + r, s]["amplitude"], recs[r, after[s]]["amplitude"]):
                raise SystemExit("replay_%s/%d didn't deliver seed %d's amplitudes" % (r, s, after[s]))
            want = cb.matched_mA(recs[r, s]["amplitude"], pulses)
            if not np.array_equal(recs["constant_" + r, s]["amplitude"], np.full(len(pulses), want)):
                raise SystemExit("constant_%s/%d isn't the constant of the rule's power" % (r, s))
    res = cb.score(recs, signal_of(seeds), pulses, drive_high(seeds, SCORED["duration_s"]))
    res.update(lead_in_difference=worst, root_commit=metas["rules"]["root_commit"], dtype=metas["rules"]["dtype"],
               calibration=metas["rules"]["calibration"], multiple=metas["rules"]["multiple"],
               gpu_hours=sum(m["wall_s"] for m in metas.values()) / 3600.0)
    base.write(a, "score", res)
    for c, v in res["suppression_pct"].items():
        print("%-16s suppression %5.1f %%  power %5.1f %%" % (c, v["whole"]["mean"], res["power_pct"][c]["mean"]))
    ci = "ci%.3g" % (100 * cb.LEVEL)
    for r, v in res["rules"].items():
        print("%-7s %-8s %s" % (r, v["verdict"], "  ".join("minus %s %+.1f [%+.1f, %+.1f]" % (
            k, v["minus"][k]["whole"]["mean"], *v["minus"][k]["whole"][ci]) for k in cb.RIVALS)))


# ---------------------------------------------------------------- the smoke run: never scored


def smoke(a, cr, cb):
    """As many copies as the widest step, every kind of controller, and only 20 ms of steady state. The rules get
    the steady-beta study's levels, rounded, so they move. Saves to ``--out``; prints no beta."""
    a.ss_ms, seeds, n = SMOKE["ss_ms"], SMOKE["seeds"], int(round(SMOKE["duration_s"] / cb.PERIOD_S))
    trace = {s: 1.5 + np.sin(np.arange(n) / 5.0 + s) for s in seeds}
    make = {"off": lambda s: cr.Constant(0.0, cb.PERIOD_S), **rules_of(cr, SMOKE_CALIBRATION, 0.95),
            "constant": lambda s: cr.Constant(1.0 + s % 10 / 10, cb.PERIOD_S),
            "replay": lambda s: cr.Replay(trace[s], cb.PERIOD_S)}
    names, recs, meta, _, finished = run(a, cr, "smoke", make, seeds, SMOKE["duration_s"])
    base.save(a, "smoke", names, recs, meta)
    finished()


def smoke_check(a, cr):
    """Is the stopped run (DIR/stopped) the unbroken one (DIR/whole) bit for bit, do the copies hold together, and
    how long would the full run take?"""
    from types import SimpleNamespace
    side = {d: SimpleNamespace(out=os.path.join(a.out, d)) for d in ("whole", "stopped")}
    metas, arr = {d: base.read(x, "smoke") for d, x in side.items()}, {}
    for d, x in side.items():
        with np.load(os.path.join(x.out, "smoke.npz")) as z:
            arr[d] = {k: z[k] for k in z.files}
    same = {k: bool(np.array_equal(arr["whole"][k], arr["stopped"][k])) for k in arr["whole"]}
    recs, seeds = base.records(side["whole"], "smoke"), SMOKE["seeds"]
    lead = all(np.array_equal(r["pre_lfp"], recs["off", s]["pre_lfp"]) for (_, s), r in recs.items())
    answered = {c: int(sum(not np.array_equal(recs[c, s]["lfp"], recs["off", s]["lfp"]) for s in seeds))
                for c in sorted({c for c, _ in recs})}
    moved = {r: int(sum(np.ptp(recs[r, s]["amplitude"]) > 0 for s in seeds)) for r in cr.MAIN_RULES}
    # every step: a 6 s steady state (one copy per seed), then 2.02 s of lead-in and its calls with every copy.
    # The steady-beta runs took 2.1, 2.6 and 3.2 s a call at 16, 64 and 104 copies: 1.9 s + 0.0125 s a copy
    def pace(copies):
        return metas["whole"]["call_s_median"] * (1.9 + 0.0125 * copies) / (1.9 + 0.0125 * metas["whole"]["copies"])
    hours = sum(300 * pace(len(part["seeds"])) + (101 + part["duration_s"] / 0.02) * pace(kinds * len(part["seeds"]))
                for part, kinds in ((CALIBRATION, 3), (CALIBRATION, 8), (CALIBRATION, 5), (SCORED, 1 + len(cr.MAIN_RULES)),
                                    (SCORED, 2 * len(cr.MAIN_RULES)))) / 3600.0
    ok = (all(same.values()) and lead and metas["stopped"]["resumed"] and not metas["whole"]["resumed"]
          and all(v == len(seeds) for c, v in answered.items() if c in ("constant", "replay"))
          and any(moved.values()) and hours <= LIMIT_H and not any(m["root_dirty"] for m in metas.values())
          and {m["root_commit"] for m in metas.values()} == {base.git(a.root, "rev-parse", "HEAD")})
    res = dict(ok=bool(ok), same=same, equal_before_first_call=lead, copies_the_circuit_answered=answered,
               copies_whose_amplitude_moved=moved, resumed=metas["stopped"]["resumed"], dtype=metas["whole"]["dtype"],
               copies=metas["whole"]["copies"], call_s_median=metas["whole"]["call_s_median"],
               full_run_gpu_hours=hours, limit_gpu_hours=LIMIT_H,
               gpu_hours=sum(m["wall_s"] for m in metas.values()) / 3600.0, root_commit=metas["whole"]["root_commit"])
    base.write(a, "smoke-check", res)
    print(json.dumps(res, indent=1))
    if not ok:
        raise SystemExit("the smoke run didn't pass")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=(*STEPS, "score", "smoke", "smoke-check"))
    ap.add_argument("--root", required=True, help="the checkout with adapters/ and controllers/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="f64+cableds")
    ap.add_argument("--checkpoint-every-s", type=float, default=600.0)
    ap.add_argument("--needs-smoke", help="start only if this smoke-check.json passed at the same, clean commit")
    a = ap.parse_args(argv)
    a.ss_ms = 6000.0
    sys.path.insert(0, os.path.abspath(a.root))
    sys.path.insert(0, base.TWIN_DIR)
    from adapters.scenarios import clinical_bursts as cb
    from adapters.scenarios import clinical_rules as cr
    if os.path.exists(os.path.join(a.out, a.step + ".json")):
        raise SystemExit("%s is done already in %s" % (a.step, a.out))
    if a.needs_smoke:
        with open(a.needs_smoke) as fh:
            passed = json.load(fh)
        if not passed["ok"] or passed["root_commit"] != base.git(a.root, "rev-parse", "HEAD") \
                or base.git(a.root, "status", "--porcelain"):
            raise SystemExit("the smoke run didn't pass at this commit, or the code has uncommitted changes")
    if a.step in (*STEPS[1:], "score"):
        first = base.read(a, "calibrate")
        if first["root_commit"] != base.git(a.root, "rev-parse", "HEAD"):
            raise SystemExit("calibration ran at another commit: check that one out to go on")
        check_calibration(first["calibration"])
    if a.step in ("calibrate", "ladder", "refine"):
        calibration_step(a, cr)
    elif a.step in ("rules", "match"):
        scored_step(a, cr, cb)
    elif a.step == "score":
        score(a, cr, cb)
    elif a.step == "smoke":
        smoke(a, cr, cb)
    else:
        smoke_check(a, cr)


if __name__ == "__main__":
    main()
