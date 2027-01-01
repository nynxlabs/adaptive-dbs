# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The clinical adaptive-DBS rules on the twin while beta changes slowly (adapters/scenarios/clinical_slow.py).

    P=twin/.venv/bin/python; S=twin/studies/clinical_slow.py; O="--root <checkout> --out DIR"
    $P -I $S rules $O    # seeds 640-659, 90 s: off and the rules, frozen
    $P -I $S match $O    # the same seeds: each rule's constant of the same power, and its blind replay
    $P -I $S score $O    # once, at the end
    $P -I $S smoke / smoke-check $O    # wiring, stop-and-go-on and speed; clinical_slow_queue.sh

The cortical drive holds 0.245 nA (the script's own) or 0.225 nA (its level between two bursts) for 30 s at a time.
These are the burst study's two levels, so only the speed of the change differs from it.

**No calibration step.** The papers set their rules on patients off medication, so with beta high; the levels are
those the steady-beta study found at 0.245 nA (`CALIBRATION`, `MULTIPLE`), and beta then changes under them.
The stepping, the saving every 10 minutes and going on after a stop are those of ``clinical_rules.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clinical_bursts as bursts  # noqa: E402
import clinical_rules as base  # noqa: E402

LOW_NA = 0.225          # what the shipped burst signals fall to
SCORED = dict(seeds=list(range(640, 660)), duration_s=90.0)
SMOKE = dict(seeds=list(range(920, 940)), duration_s=1.2, ss_ms=20.0)
SMOKE_CHANGE_S = 0.6    # the smoke run's one change of drive
# the steady-beta study's calibrate.json and refine.json: seeds 400-407, 12 s, f64+cableds
CALIBRATION = dict(centre_hz=26.0, beta_off=0.00031772485886549676, beta_at_min=0.00025086535200580966,
                   beta_at_max=1.2268682696592142e-06)
MULTIPLE = 0.95         # Little's threshold over beta_off: 49.6% time on there
LIMIT_H = 7.6           # the full run only starts if the smoke run points to this many GPU-hours or less
STEPS = ("rules", "match")


def _schedule(levels, ss_ms):
    """(times_ms, values_nA) of [(second after the first call, up?)]; the first level holds from the start."""
    from fleming_twin import dbs
    at = ss_ms + dbs.ONSET_AFTER_SS_MS
    return (np.array([0.0] + [at + 1000.0 * t for t, _ in levels[1:]]),
            np.array([base.HIGH_NA if up else LOW_NA for _, up in levels]))


def drives(cs, seeds, duration_s, ss_ms=6000.0):
    """{seed: (times_ms, values_nA)}. The 6 s steady state runs at 0.245 nA for every seed (clinical_rules.settle)."""
    return {s: _schedule(cs.changes(g, duration_s), ss_ms) for s, g in cs.starts(seeds).items()}


def smoke_drives(seeds, ss_ms):
    return {s: _schedule([(0.0, s % 2 == 0), (SMOKE_CHANGE_S, s % 2 == 1)], ss_ms) for s in seeds}


def drive_high(cs, seeds, duration_s):
    """{seed: bool per call}: was the drive up in the middle of what the reading saved with that call covers?"""
    n = int(round(duration_s / cs.PERIOD_S))
    at = (np.arange(n) + 1) * cs.PERIOD_S - bursts.READ_MID_S
    return {s: cs.is_high(g, at) for s, g in cs.starts(seeds).items()}


def run(a, cr, name, make, seeds, duration_s, drive, extra=None):
    """Simulate {condition: seed -> controller} on ``seeds`` and save step ``name``."""
    commit = base.git(a.root, "rev-parse", "HEAD")
    copies = [(c, s) for c in make for s in seeds]
    # `match` is built from the finished `rules` files; never this step's own half-written ones
    before = ["rules.json", "rules.npz"] if name == "match" else []
    a.duration_s = duration_s
    here = os.path.dirname(os.path.abspath(__file__))
    key = dict(name="slow-" + name, copies=["%s/%d" % x for x in copies], duration_s=duration_s, dtype=a.dtype,
               ss_ms=a.ss_ms, settings=json.loads(json.dumps(cr.CLINICAL_DEFAULTS)), root_commit=commit,
               study=[base.sha256(os.path.join(here, f)) for f in ("clinical_slow.py", "clinical_bursts.py")],
               inputs={f: base.sha256(os.path.join(a.out, f)) for f in before})
    recs, info, finished = base.simulate(a, cr, [(s, make[c](s)) for c, s in copies], key, drive)
    meta = dict(step=name, seeds=list(seeds), duration_s=duration_s, dtype=a.dtype, ss_ms=a.ss_ms,
                settings=dict(cr.CLINICAL_DEFAULTS), root_commit=commit, copies=len(copies), calibration=CALIBRATION,
                multiple=MULTIPLE, root_dirty=bool(base.git(a.root, "status", "--porcelain")), **(extra or {}), **info)
    base.save(a, name, ["%s/%d" % x for x in copies], recs, meta)
    finished()
    print("%s: %d copies, %.0f s" % (name, len(copies), meta["wall_s"]))


def scored_step(a, cr, cs):
    seeds, dt = SCORED["seeds"], cs.PERIOD_S
    if a.step == "rules":
        make = {"off": lambda s: cr.Constant(0.0, dt), **bursts.rules_of(cr, CALIBRATION, MULTIPLE)}
        extra = {}
    else:
        base.read(a, "rules")
        amps = {k: r["amplitude"] for k, r in base.records(a, "rules").items()}
        pulses, after = bursts.pulse_weights(len(amps["off", seeds[0]])), cs.donors(seeds)
        level = {r: {s: cs.matched_mA(amps[r, s], pulses) for s in seeds} for r in cr.MAIN_RULES}
        make = {}
        for r in cr.MAIN_RULES:
            make["constant_" + r] = lambda s, r=r: cr.Constant(level[r][s], dt)
            make["replay_" + r] = lambda s, r=r: cr.Replay(amps[r, after[s]], dt)
        extra = dict(constants_mA={r: {str(s): v for s, v in x.items()} for r, x in level.items()},
                     source={str(k): v for k, v in after.items()})
    run(a, cr, a.step, make, seeds, SCORED["duration_s"], drives(cs, seeds, SCORED["duration_s"]), extra)


def score(a, cr, cs):
    """Every check first, then the score; it's written once."""
    metas = {s: base.read(a, s) for s in STEPS}
    head = base.git(a.root, "rev-parse", "HEAD")
    if {m["root_commit"] for m in metas.values()} != {head} or any(m["root_dirty"] for m in metas.values()) \
            or base.git(a.root, "status", "--porcelain"):
        raise SystemExit("the steps and the scoring don't share one clean commit")
    recs = {**base.records(a, "rules"), **base.records(a, "match")}
    seeds, pulses = SCORED["seeds"], bursts.pulse_weights(int(round(SCORED["duration_s"] / cs.PERIOD_S)))
    if len(recs["off", seeds[0]]["amplitude"]) != len(pulses):
        raise SystemExit("the runs aren't %g s long" % SCORED["duration_s"])
    worst = max(float(np.abs(r["pre_lfp"] - recs["off", s]["pre_lfp"]).max() / np.abs(recs["off", s]["pre_lfp"]).max())
                for (_, s), r in recs.items())
    if worst > 1e-3:   # as base.lead_in
        raise SystemExit("copies of a seed differ before the first call (up to %.2g of the peak)" % worst)
    after = cs.donors(seeds)
    for r in cr.MAIN_RULES:
        for s in seeds:
            if not np.array_equal(recs["replay_" + r, s]["amplitude"], recs[r, after[s]]["amplitude"]):
                raise SystemExit("replay_%s/%d didn't deliver seed %d's amplitudes" % (r, s, after[s]))
            want = cs.matched_mA(recs[r, s]["amplitude"], pulses)
            if not np.array_equal(recs["constant_" + r, s]["amplitude"], np.full(len(pulses), want)):
                raise SystemExit("constant_%s/%d isn't the constant of the rule's power" % (r, s))
    res = cs.score(recs, pulses, drive_high(cs, seeds, SCORED["duration_s"]))
    res.update(lead_in_difference=worst, root_commit=head, dtype=metas["rules"]["dtype"], calibration=CALIBRATION,
               multiple=MULTIPLE, gpu_hours=sum(m["wall_s"] for m in metas.values()) / 3600.0)
    base.write(a, "score", res)
    d = res["drive"]["high_over_low"]
    print("DBS off: beta is %.2f times higher while the drive is up (works: %s)" % (d["mean"], res["drive"]["works"]))
    for c, v in res["suppression_pct"].items():
        print("%-16s suppression %5.1f %%  power %5.1f %%" % (c, v["whole"]["mean"], res["power_pct"][c]["whole"]["mean"]))
    ci = "ci%.3g" % (100 * cs.LEVEL)
    for r, v in res["rules"].items():
        print("%-7s %-8s %s" % (r, v["verdict"], "  ".join("minus %s %+.1f [%+.1f, %+.1f]" % (
            k, v["minus"][k]["whole"]["mean"], *v["minus"][k]["whole"][ci]) for k in cs.RIVALS)))


# ---------------------------------------------------------------- the smoke run: never scored


def smoke(a, cr, cs):
    """As many copies as the wider step, every kind of controller, one change of drive, and only 20 ms of steady
    state. Saves to ``--out``; prints no beta."""
    a.ss_ms, seeds, n = SMOKE["ss_ms"], SMOKE["seeds"], int(round(SMOKE["duration_s"] / cs.PERIOD_S))
    trace = {s: 1.5 + np.sin(np.arange(n) / 5.0 + s) for s in seeds}
    make = {"off": lambda s: cr.Constant(0.0, cs.PERIOD_S), **bursts.rules_of(cr, CALIBRATION, MULTIPLE),
            "constant": lambda s: cr.Constant(1.0 + s % 10 / 10, cs.PERIOD_S),
            "replay": lambda s: cr.Replay(trace[s], cs.PERIOD_S)}
    run(a, cr, "smoke", make, seeds, SMOKE["duration_s"], smoke_drives(seeds, a.ss_ms))


def full_hours(call_s, copies, n_rules):
    """GPU-hours of `rules` and `match` from the smoke run's seconds a call: a 6 s steady state (one copy per seed),
    then 2.02 s of lead-in and the calls. The pace against copies is the burst study's smoke formula."""
    def pace(n):
        return call_s * (1.9 + 0.0125 * n) / (1.9 + 0.0125 * copies)
    n = len(SCORED["seeds"])
    return sum(300 * pace(n) + (101 + SCORED["duration_s"] / 0.02) * pace(kinds * n) for kinds in (1 + n_rules, 2 * n_rules)) / 3600.0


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
    recs, seeds, w = base.records(side["whole"], "smoke"), SMOKE["seeds"], metas["whole"]
    lead = all(np.array_equal(r["pre_lfp"], recs["off", s]["pre_lfp"]) for (_, s), r in recs.items())
    answered = {c: int(sum(not np.array_equal(recs[c, s]["lfp"], recs["off", s]["lfp"]) for s in seeds))
                for c in sorted({c for c, _ in recs})}
    hours = full_hours(w["call_s_median"], w["copies"], len(cr.MAIN_RULES))
    ok = (all(same.values()) and lead and metas["stopped"]["resumed"] and not w["resumed"]
          and all(v == len(seeds) for c, v in answered.items() if c in ("constant", "replay"))
          and hours <= LIMIT_H and not any(m["root_dirty"] for m in metas.values())
          and {m["root_commit"] for m in metas.values()} == {base.git(a.root, "rev-parse", "HEAD")})
    res = dict(ok=bool(ok), same=same, equal_before_first_call=lead, copies_the_circuit_answered=answered,
               resumed=metas["stopped"]["resumed"], dtype=w["dtype"], copies=w["copies"], call_s_median=w["call_s_median"],
               full_run_gpu_hours=hours, limit_gpu_hours=LIMIT_H,
               gpu_hours=sum(m["wall_s"] for m in metas.values()) / 3600.0, root_commit=w["root_commit"])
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
    from adapters.scenarios import clinical_rules as cr
    from adapters.scenarios import clinical_slow as cs
    if os.path.exists(os.path.join(a.out, a.step + ".json")):
        raise SystemExit("%s is done already in %s" % (a.step, a.out))
    head, dirty = base.git(a.root, "rev-parse", "HEAD"), base.git(a.root, "status", "--porcelain")
    if a.needs_smoke:
        with open(a.needs_smoke) as fh:
            passed = json.load(fh)
        if not passed["ok"] or passed["root_commit"] != head or dirty:
            raise SystemExit("the smoke run didn't pass at this commit, or the code has uncommitted changes")
    if a.step == "match":      # what `score` would refuse later, before the hours are spent
        first = base.read(a, "rules")
        if first["root_commit"] != head:
            raise SystemExit("the rules ran at another commit: check that one out to go on")
        if first["root_dirty"] or dirty:
            raise SystemExit("uncommitted files in the checkout, now or when the rules ran: `score` would refuse this run")
    if a.step in STEPS:
        scored_step(a, cr, cs)
    elif a.step == "score":
        score(a, cr, cs)
    elif a.step == "smoke":
        smoke(a, cr, cs)
    else:
        smoke_check(a, cr)


if __name__ == "__main__":
    main()
