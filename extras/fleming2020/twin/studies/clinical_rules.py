# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The clinical adaptive-DBS rules on the twin (adapters/scenarios/clinical_rules.py), many seeds at once.

    P=twin/.venv/bin/python; S=twin/studies/clinical_rules.py; O="--root <checkout> --out DIR"
    $P -I $S calibrate $O --seed-start 400 --seeds 8 --duration-s 12    # off, Vmin, Vmax
    $P -I $S ladder    $O --seed-start 400 --seeds 8 --duration-s 12    # Little's threshold
    $P -I $S refine    $O --seed-start 400 --seeds 8 --duration-s 12    # its one finer pass
    $P -I $S run       $O --seed-start 420 --seeds 8 --duration-s 45    # the frozen comparison, in two
    $P -I $S run       $O --seed-start 428 --seeds 8 --duration-s 45    # halves so a stop costs less
    $P -I $S summary   $O --seed-start 420 --seeds 16

A follow-up holds one rule against a constant close to its own power, in a folder of its own
(clinical_rules_follow.sh):

    $P -I $S constant  $O --amp-mA 1.37 --seed-start 420 --seeds 16 --duration-s 45
    $P -I $S compare   $O --first <the first run's DIR> --amp-mA 1.37 --rules dual dual_high

The replay control plays each main rule's saved amplitudes back on the next seed (clinical_rules_replay.sh):

    $P -I $S replay         $O --first <the first run's DIR> --duration-s 45
    $P -I $S replay-compare $O --first <the first run's DIR>

The steps run in that order, each reading the one before from DIR; a finished step is never rerun.
Controllers, calibration and measures are the core's, imported from ``--root``; this file only steps the
twin: a 6 s steady state per seed at the script's bias (0.245 nA, "high"), 2.02 s DBS off (the
readouts warm up on it), then one call per 20 ms. A step saves its whole state every 10 minutes
(pawtrace's checkpoint store, ``DIR/checkpoints``), and on SIGTERM or SIGUSR1 before it stops with code 75.
The same command goes on from there, bit for bit; with other code, seeds or inputs it refuses.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

TWIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIGH_NA = 0.245


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def git(path, *args):
    return subprocess.run(["git", "-C", path, *args], capture_output=True, text=True).stdout.strip()


def simulate(a, cr, copies, key, drive=None):
    """Run ``copies`` [(seed, controller)] together; one core record per copy. ``key`` (JSON) says what the run
    depends on: a checkpoint made with another one isn't used. ``drive``: {seed: (times_ms, values_nA)}, a cortical
    drive that steps during the run (``Twin.set_bias_schedule``); without it the drive stays at ``HIGH_NA``."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    sys.path.insert(0, TWIN_DIR)
    from fleming_twin import batch, network, precision
    from fleming_twin import checkpoint as ckpt
    from pawtrace import checkpoint as pck
    code = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(TWIN_DIR, "fleming_twin", "*.py"))) + [os.path.abspath(__file__)]:
        with open(p, "rb") as fh:
            code.update(fh.read() + b"\0")
    schedules = None if drive is None else [drive[s] for s, _ in copies]
    if drive is not None:
        key = dict(key, drive=hashlib.sha256(b"".join(
            np.asarray(x, float).tobytes() for s in sorted(drive) for x in drive[s])).hexdigest())
    key = dict(key, twin_code=code.hexdigest(), jax=jax.__version__, backend=jax.default_backend())
    store = pck.for_run(default_root=os.path.join(a.out, "checkpoints"), every_s=a.checkpoint_every_s, keep=2)
    lane = store.lane("clinical-" + key["name"], key=key)
    try:
        ck = lane.latest()
    except pck.KeyMismatch as e:
        raise SystemExit("%s: a saved state from another run is in the way (%s); delete it to start over" % (
            a.out, e)) from None
    prec = precision.parse(a.dtype)
    seeds = sorted({s for s, _ in copies})
    t0, before, state = time.time(), 0.0, None
    done, clock = [0], []
    if ck is not None:
        s_ = ck.read_json("runner.json")
        tw = ckpt.load_twin(ck.path, s_["twin"])
        tw.set_bias_schedule(schedules)   # not in the saved state: the key holds the drive
        loop = ckpt.load_loop(tw, ck.path, s_["loop"])
        with open(ck.file("run.pkl"), "rb") as fh:   # our own file, checked against the store's hashes
            state = pickle.load(fh)
        done[0], before = state["k"] + 1, s_["wall_s"]
        lane.resumed(ck)
        print("going on from t = %.1f s, %.0f s wall before" % (done[0] * 0.02, before), flush=True)
    else:
        tw = settle(a, copies, seeds, prec, batch, network, jax, jnp)
        tw.set_bias_schedule(schedules)
        print("%d steady states, %d copies, %.0f s" % (len(seeds), len(copies), time.time() - t0), flush=True)
        loop = batch.ClosedLoop(tw, a.ss_ms)
    n = int(round(a.duration_s / 0.02))
    stop = ckpt.StopRequest().install()

    def after(k, snapshot):
        if k == n - 1 or not (stop.requested or lane.due(k)):
            return
        with lane.save(k) as folder:
            s = dict(twin=ckpt.save_twin(tw, folder), loop=ckpt.save_loop(loop, folder),
                     wall_s=time.time() - t0 + before)
            with open(os.path.join(folder, "run.pkl"), "wb") as fh:
                pickle.dump(snapshot(), fh, protocol=5)
            with open(os.path.join(folder, "runner.json"), "w") as fh:
                json.dump(s, fh)
        if stop.requested:
            lane.close()
            print("stopped at t = %.1f s; the same command goes on" % ((k + 1) * 0.02), flush=True)
            sys.exit(ckpt.EXIT_CHECKPOINTED)

    def step(amps):
        obs = loop.step(amps)
        done[0] += 1
        clock.append(time.time())
        if done[0] % 25 == 0:
            print("t = %.1f s, %.0f s wall" % (done[0] * 0.02, time.time() - t0 + before), flush=True)
        return obs

    def start():
        obs = loop.start()
        clock.append(time.time())
        print("first call after %.0f s wall" % (time.time() - t0), flush=True)
        return obs

    recs = cr.run_batch(start, step, [c for _, c in copies], a.duration_s, state=state, after=after)
    call_s = np.diff(clock) if len(clock) > 1 else np.full(1, np.nan)
    info = dict(wall_s=time.time() - t0 + before, call_s_median=float(np.median(call_s)),
                call_s_mean=float(call_s.mean()), resumed=ck is not None, device=jax.devices()[0].device_kind, jax=jax.__version__)
    return recs, info, lane.finish


def settle(a, copies, seeds, prec, batch, network, jax, jnp):
    """One settled network per seed, copied for each condition."""
    ss = batch.Twin(batch.seed_keys([1000 + s for s in seeds]), prec)
    ss.advance_to(int(round(a.ss_ms / network.DT)))
    tw = batch.copies(ss, [seeds.index(s) for s, _ in copies],
                      jnp.stack([jax.random.fold_in(jax.random.PRNGKey(s), 10) for s, _ in copies]))
    del ss
    tw.bias = jnp.asarray(np.full(len(copies), HIGH_NA), prec["input"])
    return tw


def save(a, name, labels, recs, meta):
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, name + ".tmp.npz")
    # float32 keeps the LFP to 7 digits; the controllers saw it at full precision
    np.savez_compressed(tmp, labels=np.array(labels), **{
        k: np.stack([r[k] for r in recs]).astype(np.float32 if "lfp" in k else np.float64) for k in recs[0]})
    os.replace(tmp, os.path.join(a.out, name + ".npz"))
    write(a, name, meta)


def write(a, name, obj):
    path = os.path.join(a.out, name + ".json")
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + ".tmp", path)


def read(a, name):
    path = os.path.join(a.out, name + ".json")
    if not os.path.exists(path):
        raise SystemExit("%s is missing: run that step first" % path)
    with open(path) as fh:
        return json.load(fh)


def records(a, name):
    """{(condition, seed): record} of a saved step."""
    with np.load(os.path.join(a.out, name + ".npz")) as z:
        arr = {k: z[k] for k in z.files}
    out = {}
    for i, lab in enumerate(arr.pop("labels")):
        c, s = str(lab).split("/")
        out[c, int(s)] = {k: np.asarray(v[i], float) for k, v in arr.items()}
    return out


def first_run(a, new):
    """(records of the first run by (condition, seed), its seeds, its beta peak), once its settings match
    ``new``'s. Only read."""
    from types import SimpleNamespace
    first = SimpleNamespace(out=a.first)
    parts = [os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join(a.first, "run-*.json")))]
    if not parts:
        raise SystemExit("no finished run in %s" % a.first)
    for m in [read(first, p) for p in parts]:
        for k in ("settings", "duration_s", "dtype", "ss_ms"):
            if m[k] != new[k]:
                raise SystemExit("the first run and this one differ in %s" % k)
    old = {k: v for p in parts for k, v in records(first, p).items()}
    return old, sorted({s for _, s in old}), read(first, "calibrate")["calibration"]["centre_hz"]


def lead_in(added, old):
    """How far the runs before the first controller call differ from the first run's, as a share of the peak.
    There every copy of a seed is the same network, so this checks that the seeds are the same ones."""
    def off(s):
        return old["off", s]["pre_lfp"]
    worst = max(float(np.abs(r["pre_lfp"] - off(s)).max() / np.abs(off(s)).max()) for (_, s), r in added.items())
    if worst > 1e-3:
        raise SystemExit("a seed's DBS-off lead-in differs from the first run's (up to %.2g of its peak)" % worst)
    return worst


def replay_compare(a, cr):
    """Each main rule against its own amplitudes replayed blind, seed by seed."""
    added = records(a, "replay")
    old, seeds, centre = first_run(a, read(a, "replay"))
    if sorted(added) != sorted(("replay_" + r, s) for r in cr.MAIN_RULES for s in seeds):
        raise SystemExit("the replay must hold every main rule on exactly the first run's seeds")
    worst, source = lead_in(added, old), cr.next_seed(seeds)
    for (c, s), r in added.items():
        if not np.array_equal(r["amplitude"], old[c.partition("_")[2], source[s]]["amplitude"]):
            raise SystemExit("%s/%d didn't deliver seed %d's amplitudes" % (c, s, source[s]))
    labels = cr.LABELS + tuple("replay_" + r for r in cr.MAIN_RULES)
    per_seed = [cr.measures({c: {**old, **added}[c, s] for c in labels}, centre) for s in seeds]
    res = dict(seeds=seeds, source={str(k): v for k, v in source.items()}, lead_in_difference=worst, rules={},
               per_seed=per_seed)
    for rule in cr.MAIN_RULES:
        for w in ("", *("@%g-%gs" % w for w in cr.CLINICAL_DEFAULTS["windows_s"])):
            def col(c, k, w=w):
                return np.array([m[c][k + w] for m in per_seed])
            blind = "replay_" + rule
            diff = col(rule, "suppression_pct") - col(blind, "suppression_pct")
            p = {"feedback": {**cr._ci(diff), **cr._ci(diff, 1 - 0.05 / cr.RULES_RUN)},
                 "power_difference": cr._ci(col(rule, "power_pct") - col(blind, "power_pct")),
                 "replay_suppression_pct": cr._ci(col(blind, "suppression_pct")),
                 "replay_gain_over_constant": cr._ci(col(blind, "gain_over_constant")),
                 "replay_gain_over_constant_linear": cr._ci(col(blind, "gain_over_constant_linear"))}
            res["rules"][rule + w] = p
            f, g = p["feedback"], p["replay_gain_over_constant"]
            print("%-15s feedback %+5.1f [%+.1f, %+.1f]  power %+4.1f  replay over constant %+5.1f [%+.1f, %+.1f]" % (
                rule + w, f["mean"], *f["ci95"], p["power_difference"]["mean"], g["mean"], *g["ci95"]))
    write(a, "replay-compare", res)


def compare(a, cr):
    """The first run's rules against the added constant, seed by seed. The first run's files are only read."""
    old, seeds, centre = first_run(a, read(a, "constant"))
    add, lab = records(a, "constant"), "const_%g" % a.amp_mA
    if sorted(s for _, s in add) != seeds:
        raise SystemExit("the added constant must run on exactly the first run's seeds")
    worst = lead_in(add, old)
    cfg = {"constants_mA": sorted({*cr.CLINICAL_DEFAULTS["constants_mA"], a.amp_mA})}
    per_seed = [cr.measures({**{c: old[c, s] for c in cr.LABELS}, lab: add[lab, s]}, centre, cfg) for s in seeds]
    res = dict(constant=lab, seeds=seeds, lead_in_difference=worst, pairs={}, per_seed=per_seed,
               measured=cr.summarize(per_seed)["measures"][lab])
    for rule in a.rules:
        for w in ("", *("@%g-%gs" % w for w in cr.CLINICAL_DEFAULTS["windows_s"])):
            p = {k: cr._ci(np.array([m[rule][k + w] - m[lab][k + w] for m in per_seed]))
                 for k in ("suppression_pct", "power_pct")}
            p.update({k: cr._ci(np.array([m[rule][k + w] for m in per_seed]))
                      for k in ("gain_over_constant", "gain_over_constant_linear")})
            res["pairs"][rule + w] = p
            print("%-18s suppression %+5.1f [%+.1f, %+.1f]  power %+4.1f [%+.1f, %+.1f]  gain %+5.1f [%+.1f, %+.1f]" % (
                rule + w, *(v for k in ("suppression_pct", "power_pct", "gain_over_constant")
                            for v in (p[k]["mean"], *p[k]["ci95"]))))
    write(a, "compare", res)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("calibrate", "ladder", "refine", "run", "summary", "constant", "compare",
                                     "replay", "replay-compare"))
    ap.add_argument("--root", required=True, help="the checkout with adapters/ and controllers/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-start", type=int)
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--duration-s", type=float)
    ap.add_argument("--amp-mA", type=float, help="constant, compare: the added constant amplitude")
    ap.add_argument("--first", help="compare, replay, replay-compare: the finished first run")
    ap.add_argument("--rules", nargs="+", help="compare: the rules to hold against it, main one first")
    ap.add_argument("--dtype", default="f64+cableds")
    ap.add_argument("--checkpoint-every-s", type=float, default=600.0)
    ap.add_argument("--ss-ms", type=float, default=6000.0, help="steady state; shorter only for a wiring check")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.abspath(a.root))
    from adapters.scenarios import clinical_rules as cr

    if a.step in ("constant", "compare") and not a.amp_mA:
        ap.error("this step needs --amp-mA")
    if a.step == "compare":
        compare(a, cr)
        return
    if a.step in ("replay", "replay-compare") and not a.first:
        ap.error("this step needs --first")
    if a.step == "replay-compare":
        replay_compare(a, cr)
        return
    source = {}
    if a.step == "replay":   # the first run's seeds, no others
        for p in sorted(glob.glob(os.path.join(a.first, "run-*.npz"))):
            with np.load(p) as z:
                source.update({str(c): amp for c, amp in zip(z["labels"], z["amplitude"], strict=True)})
        used = sorted({int(c.split("/")[1]) for c in source})
        a.seed_start, a.seeds = (used[0], len(used)) if used else (None, 0)
    if a.step == "summary":
        cal = read(a, "calibrate")["calibration"]
        want = set(range(a.seed_start or 0, (a.seed_start or 0) + (a.seeds or 0)))
        parts = [os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join(a.out, "run-*.json")))]
        metas = [read(a, p) for p in parts]
        have = [s for m in metas for s in m["seeds"]]
        if not want or sorted(have) != sorted(want):
            raise SystemExit("summary needs exactly the seeds of --seed-start/--seeds; have %s" % sorted(have))
        for k in ("settings", "duration_s", "dtype", "ss_ms", "multiple", "calibration"):
            if any(m[k] != metas[0][k] for m in metas):
                raise SystemExit("the run's parts differ in %s" % k)
        recs = {k: v for p in parts for k, v in records(a, p).items()}
        per_seed = [cr.measures({c: recs[c, s] for c in cr.LABELS}, cal["centre_hz"])
                    for s in sorted({s for _, s in recs})]
        res = cr.summarize(per_seed)
        write(a, "summary", dict(res, per_seed=per_seed))
        for lab, m in res["measures"].items():
            g = m["gain_over_constant"]
            print("%-15s suppression %6.1f %%  power %6.1f %%  over constant %+5.1f [%+.1f, %+.1f] (linear %+5.1f)" % (
                lab, m["suppression_pct"]["mean"], m["power_pct"]["mean"], g["mean"], *g["ci95"],
                m["gain_over_constant_linear"]["mean"]))
            for k in sorted(m):
                if k.startswith("gain_over_constant@"):
                    print("%-15s   over constant, %-8s %+5.1f [%+.1f, %+.1f]" % (
                        "", k.partition("@")[2], m[k]["mean"], *m[k]["ci95"]))
        return
    if a.seed_start is None or not a.seeds or not a.duration_s:
        ap.error("this step needs --seed-start, --seeds and --duration-s")
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    name = "run-%d-%d" % (seeds[0], seeds[-1]) if a.step == "run" else a.step
    if os.path.exists(os.path.join(a.out, name + ".json")):
        raise SystemExit("%s is done already in %s" % (name, a.out))
    extra = {}
    calibrated = a.step not in ("calibrate", "constant", "replay")
    if calibrated and read(a, "calibrate")["root_commit"] != git(a.root, "rev-parse", "HEAD"):
        raise SystemExit("calibration ran at another commit: check that one out to go on")
    d = cr.CLINICAL_DEFAULTS
    if a.step == "calibrate":
        make = {c: (lambda amp=amp: cr.Constant(amp, d["control_period_s"]))
                for c, amp in (("off", 0.0), ("vmin", d["amp_min_mA"]), ("vmax", d["amp_max_mA"]))}
    elif a.step == "replay":
        after, dt = cr.next_seed(seeds), d["control_period_s"]
        make = {"replay_" + r: (lambda s, r=r: cr.Replay(source["%s/%d" % (r, after[s])], dt)) for r in cr.MAIN_RULES}
        extra = dict(source={str(k): v for k, v in after.items()}, first=os.path.abspath(a.first))
    elif a.step == "constant":
        make = {"const_%g" % a.amp_mA: lambda: cr.Constant(a.amp_mA, d["control_period_s"])}
    elif a.step in ("ladder", "refine"):
        cal = read(a, "calibrate")["calibration"]
        coarse = read(a, "ladder") if a.step == "refine" else None
        if coarse and coarse["seeds"] != seeds:
            raise SystemExit("the finer pass uses the ladder's seeds, %s" % coarse["seeds"])
        levels = cr.refine(dict(coarse["time_on"])) if coarse else d["ladder"]
        if not levels:   # nothing on the other side of 50%: the ladder's choice stands
            write(a, "refine", dict(step="refine", seeds=seeds, chosen=coarse["chosen"], time_on=[], note="no bracket"))
            print("no finer pass: 50% isn't between two steps")
            return
        make = {repr(m): (lambda m=m: cr.ladder(cal, [m])[m]) for m in levels}
    else:
        before = read(a, "calibrate")
        finer = read(a, "refine")
        if set(seeds) & (set(before["seeds"]) | set(finer["seeds"])):
            raise SystemExit("the comparison's seeds must not be calibration seeds")
        cal, multiple = before["calibration"], finer["chosen"]["multiple"]
        extra = dict(calibration=cal, multiple=multiple)
        make = {c: (lambda c=c: cr.make_rules(cal, multiple)[c]) for c in cr.LABELS}
    copies = [(c, s) for c in make for s in seeds]
    # what the numbers depend on: the code, the copies, and the files their controllers were built from
    used = [os.path.join(a.out, f + ".json") for f in ("calibrate", "ladder", "refine")]
    used += sorted(glob.glob(os.path.join(a.first, "run-*.npz"))) if a.step == "replay" else []
    key = dict(name=name, copies=["%s/%d" % x for x in copies], duration_s=a.duration_s, dtype=a.dtype, ss_ms=a.ss_ms,
               settings=json.loads(json.dumps(d)), root_commit=git(a.root, "rev-parse", "HEAD"),
               root_diff=hashlib.sha256(git(a.root, "diff", "HEAD").encode()).hexdigest(),
               inputs={os.path.basename(p): sha256(p) for p in used if os.path.exists(p)})
    recs, info, finished = simulate(a, cr, [(s, make[c](s) if source else make[c]()) for c, s in copies], key)
    meta = dict(step=a.step, seeds=seeds, duration_s=a.duration_s, dtype=a.dtype, ss_ms=a.ss_ms, settings=dict(d),
                root_commit=git(a.root, "rev-parse", "HEAD"),
                root_dirty=bool(git(a.root, "status", "--porcelain")), **extra, **info)
    by = {}
    for (c, _s), r in zip(copies, recs, strict=True):
        by.setdefault(c, []).append(r)
    if a.step == "calibrate":
        meta["calibration"] = cr.calibrate(by["off"], by["vmin"], by["vmax"])
    elif a.step in ("ladder", "refine"):
        # pairs, not an object: JSON would turn the levels into strings
        meta["time_on"] = [[float(c), [cr.time_on(r, d["calibration_settle_s"]) for r in v]] for c, v in by.items()]
        both = meta["time_on"] + (coarse["time_on"] if coarse else [])
        meta["chosen"] = cr.choose_threshold(dict(both))
    save(a, name, ["%s/%d" % x for x in copies], recs, meta)
    finished()   # the saved step holds everything: its checkpoints have done their job
    show = ("calibration", "chosen", "wall_s", "call_s_median", "call_s_mean")
    print(json.dumps({k: meta[k] for k in show if k in meta}, indent=1))


if __name__ == "__main__":
    main()
