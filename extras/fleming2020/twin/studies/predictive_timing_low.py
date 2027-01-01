# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""At low power, do pulses that follow the beta bursts beat the best steady and the best blind stimulation of the
same power? Fixed patterns on the twin, no controller. A follow-up of ``predictive_timing.py``, whose circuit, burst
signals, ramps, scored window and beta reading it keeps.

    P=twin/.venv/bin/python; S=twin/studies/predictive_timing_low.py
    $P -I $S plan     --out DIR      # the patterns and their power; no simulation
    $P -I $S screen   --out DIR      # ten blind patterns and DBS off on the first study's seeds, 12 s
    $P -I $S choose   --out DIR      # the one that removes most beta there -> DIR/pick.json; the cost check
    $P -I $S final    --out DIR      # new seeds, 30 s: off, on_time, late, constant, blind (needs pick.json)
    $P -I $S score    --out DIR

A blind pattern goes on and off with a fixed period and never looks at the drive: its phase is drawn from the seed. Each
seed's constant and blind pattern have the power of that seed's ``on_time`` (1.5 mA peak): on-time per period in
whole 20 ms calls, then the peak solved for exactly that power, so it ends up near its nominal value.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predictive_timing as pt
from predictive_timing import bw, sig

PEAK_MA = 1.5
FULL = 1500                                     # calls in the shipped burst signals' 30 s
BLIND = ((1.5, 30), (1.65, 30),                 # (nominal peak in mA, period in calls: 0.6, 1.2 and 3 s)
         (1.4, 60), (1.5, 60), (1.65, 60), (1.85, 60),
         (1.4, 150), (1.5, 150), (1.65, 150), (1.85, 150))
SCREEN = dict(seeds=range(440, 450), calls=600)
FINAL = dict(seeds=range(450, 470), calls=FULL)
CONDITIONS = ("off", "on_time", "late", "constant", "blind")
CONTRASTS = (("on_time", "constant"), ("on_time", "blind"), ("late", "blind"), ("late", "constant"),
             ("on_time", "late"), ("blind", "constant"))
MARGIN = 3.0                                    # points of beta suppression
SETUP_CALLS = 430                               # compiling and the steady states, in calls (the first study: 960 s at 2.24 s)
LIMIT_S = 9000.0                                # both runs together, 2.5 GPU-hours


def name_of(c):
    return "blind@%gmA/%gs" % (c[0], c[1] * pt.PERIOD_S)


@functools.cache
def weights():
    return pt.pulse_weights(FULL)


@functools.cache
def followed(seed):
    """({off, on_time, late, constant} over the full 30 s, (first, end) scored calls), as in the first study."""
    high = pt.drive_high(sig.burst_signal(seed), FULL)
    bursts = pt.usable_bursts(high)
    k0, k1 = pt.window(bursts)
    on, flat = pt.ramped(bursts, PEAK_MA, FULL), np.zeros(FULL)
    flat[k0:k1] = np.sqrt(pt.power(on[k0:k1], weights()[k0:k1]))
    return dict(off=np.zeros(FULL), on_time=on, late=pt.shifted(on, pt.SHIFT_CALLS), constant=flat), (k0, k1)


def ramped_rows(on, peaks):
    """``pt.ramped`` for many on/off rows at once, each with its own peak."""
    amp, now = np.zeros(on.shape), np.zeros(len(on))
    for k in range(on.shape[1]):
        now = np.where(on[:, k], np.minimum(now + pt.STEP_MA, peaks), np.maximum(now - pt.STEP_MA, 0.0))
        amp[:, k] = now
    return amp


def blind(cand, seed, k0, k1, target, n):
    """(amplitude per call, peak): on and off with ``cand``'s period inside calls [k0, k1), with power ``target`` there."""
    nominal, period = cand
    phase = int(np.random.default_rng([seed, period]).integers(period))
    k = np.arange(k0, k1)
    # one row per number of on-calls in a period; the last ramp down ends inside the window
    on = ((k - k0 + phase) % period < np.arange(2, period + 1)[:, None]) & (k < k1 - pt.RAMP_CALLS)
    w = weights()[k0:k1] / weights()[k0:k1].sum()

    def too_weak(peaks):
        return ramped_rows(on, peaks) ** 2 @ w < target
    lo, hi = np.zeros(len(on)), np.full(len(on), 3.0)
    reachable = ~too_weak(hi)
    for _ in range(40):
        mid = (lo + hi) / 2
        weak = too_weak(mid)
        lo, hi = np.where(weak, mid, lo), np.where(weak, hi, mid)
    i = np.argmin(np.where(reachable, np.abs(hi - nominal), np.inf))
    amp = np.zeros(n)
    amp[k0:k1] = ramped_rows(on[i:i + 1], hi[i:i + 1])[0]
    return amp, float(hi[i])


def screen_copies():
    n, w = SCREEN["calls"], weights()
    labels, plan, facts = [], [], {}
    for s in SCREEN["seeds"]:
        pats, (k0, _) = followed(s)
        k1 = n - pt.READ_LAG_CALLS
        target = pt.power(pats["on_time"][k0:k1], w[k0:k1])
        made = {name_of(c): blind(c, s, k0, k1, target, n) for c in BLIND}
        facts[str(s)] = dict(signal=sig.burst_signal(s), window=[k0, k1], target_mA2=target, peak_mA={c: p for c, (_, p) in made.items()},
                             power_mA2={c: pt.power(x[k0:k1], w[k0:k1]) for c, (x, _) in made.items()})
        for c, x in {"off": np.zeros(n), **{c: x for c, (x, _) in made.items()}}.items():
            labels.append((c, s))
            plan.append(x)
    return labels, np.stack(plan), facts


def final_copies(cand):
    w = weights()
    labels, plan, facts = [], [], {}
    for s in FINAL["seeds"]:
        pats, (k0, k1) = followed(s)
        x, peak = blind(cand, s, k0, k1, pt.power(pats["on_time"][k0:k1], w[k0:k1]), FULL)
        got = dict(pats, blind=x)
        facts[str(s)] = dict(signal=sig.burst_signal(s), window=[k0, k1], blind=name_of(cand), blind_peak_mA=peak,
                             constant_mA=float(got["constant"].max()),
                             power_mA2={c: pt.power(x[k0:k1], w[k0:k1]) for c, x in got.items()})
        labels += [(c, s) for c in CONDITIONS]
        plan += [got[c] for c in CONDITIONS]
    return labels, np.stack(plan), facts


# ---------------------------------------------------------------- the choice and the score


def suppressions(got, facts, conditions):
    """{part of the window: {condition: % below the same seed's DBS off, one value per seed}}."""
    seeds = [int(s) for s in facts]
    n = len(got["off", seeds[0]]["amp"])
    masks = pt.reading_masks({int(s): f["window"] for s, f in facts.items()}, n)
    return {part: {c: np.array([pt.suppression(got[c, s]["beta_end"], got["off", s]["beta_end"], keep(s)) for s in seeds])
                   for c in conditions} for part, keep in masks.items()
            if any(keep(s).any() for s in seeds) and all(keep(s).any() for s in seeds)}


def choose(got, facts):
    """The blind pattern with the highest mean suppression over the screening seeds (the first one listed, if tied)."""
    sup = suppressions(got, facts, [name_of(c) for c in BLIND])[""]
    best = max(BLIND, key=lambda c: sup[name_of(c)].mean())
    return dict(pick=list(best), name=name_of(best), suppression={c: pt.interval(v) for c, v in sup.items()})


def cost(meta):
    """GPU seconds of both runs, from the screen's median call, so a pause for other work doesn't count."""
    step, setup = meta["call_s_median"], SETUP_CALLS * meta["call_s_median"]
    return dict(screen_s=setup + SCREEN["calls"] * step, final_s=setup + FINAL["calls"] * step,
                total_s=2 * setup + (SCREEN["calls"] + FINAL["calls"]) * step)


def reading(d):
    """better: 3 points or more, and the interval leaves out 0. can't: the interval's top is below 3. Else unclear."""
    if d["mean"] >= MARGIN and d["ci95"][0] > 0:
        return "better"
    return "can't be %g points better" % MARGIN if d["ci95"][1] < MARGIN else "unclear"


def verdict(on_minus_constant, on_minus_blind):
    """(verdict, the rivals behind a loss)."""
    got = {"constant": reading(on_minus_constant), "blind": reading(on_minus_blind)}
    if set(got.values()) == {"better"}:
        return "win", []
    lost = [c for c, r in got.items() if r.startswith("can't")]
    return ("loss" if lost else "unclear"), lost


def score(got, facts):
    """Differences paired by seed, averaged over the seeds that share a burst signal; intervals over the ten signals."""
    seeds, signals = [int(s) for s in facts], np.array([f["signal"] for f in facts.values()])
    sup = suppressions(got, facts, CONDITIONS[1:])

    def over(x):
        return pt.interval([x[signals == g].mean() for g in np.unique(signals)])
    w = pt.pulse_weights(len(got["off", seeds[0]]["amp"]))
    power = {c: np.array([pt.power(got[c, s]["amp"][slice(*facts[str(s)]["window"])], w[slice(*facts[str(s)]["window"])])
                          for s in seeds]) for c in CONDITIONS[1:]}
    diff = {"%s-%s" % (a, b): {part or "whole": over(v[a] - v[b]) for part, v in sup.items()} for a, b in CONTRASTS}
    word, lost = verdict(diff["on_time-constant"]["whole"], diff["on_time-blind"]["whole"])
    return dict(seeds=seeds, verdict=word, lost_to=lost, late_against_blind=reading(diff["late-blind"]["whole"]),
                suppression={c: {part or "whole": over(v[c]) for part, v in sup.items()} for c in CONDITIONS[1:]},
                contrasts=diff, power_pct={c: over(100.0 * p / 2.5 ** 2) for c, p in power.items()},
                largest_power_gap_pct=float(max(np.abs(100 * (p / power["on_time"] - 1)).max() for p in power.values())),
                per_seed_suppression={c: v.tolist() for c, v in sup[""].items()})


# ---------------------------------------------------------------- the command line


def args_for(a, stage):
    """The arguments ``pt.run`` and ``pt.load`` read."""
    n = (SCREEN if stage == "screen" else FINAL)["calls"]
    return argparse.Namespace(out=os.path.join(a.out, stage), duration_s=n * pt.PERIOD_S, dtype="f64+cableds",
                              checkpoint_every_s=a.checkpoint_every_s, min_free_gb=10.0, leave_after=0)


def picked(a):
    with open(os.path.join(a.out, "pick.json")) as fh:
        p = json.load(fh)
    if tuple(p["pick"]) not in BLIND or p["screen_sha256"] != digest(a):
        raise SystemExit("pick.json doesn't belong to this screen")
    return p


def digest(a):
    with open(os.path.join(a.out, "screen", "table.npz"), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "screen", "choose", "final", "score"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint-every-s", type=float, default=900.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cmd in ("screen", "final") and bw.code_state(pt.ROOT)["twin_dirty"]:
        raise SystemExit("the code has uncommitted changes")
    if a.cmd == "plan":
        labels, plan, facts = screen_copies()
        for s, f in facts.items():
            print("screen %s signal %2d calls %d-%d power %.4f peaks %s" % (
                s, f["signal"], *f["window"], f["target_mA2"], " ".join("%.3f" % p for p in f["peak_mA"].values())))
        for c in BLIND:
            facts = final_copies(c)[2]
            gap = max(abs(p / f["power_mA2"]["on_time"] - 1) for f in facts.values() for k, p in f["power_mA2"].items() if k != "off")
            peaks = [f["blind_peak_mA"] for f in facts.values()]
            print("final with %-16s peaks %.3f-%.3f mA, constants %.3f-%.3f mA, power within %.3f %%" % (
                name_of(c), min(peaks), max(peaks), min(f["constant_mA"] for f in facts.values()),
                max(f["constant_mA"] for f in facts.values()), 100 * gap))
    elif a.cmd == "screen":
        pt.run(args_for(a, "screen"), screen_copies(), "predictive_timing_low_screen", __file__)
    elif a.cmd == "choose":
        copies = screen_copies()
        got, meta = pt.load(args_for(a, "screen"), copies)
        res = dict(choose(got, copies[2]), cost=cost(meta), screen_sha256=digest(a), twin_commit=meta["twin_commit"])
        pt.write(os.path.join(a.out, "pick.json"), res)
        print("picked %s; both runs: %.0f GPU-seconds" % (res["name"], res["cost"]["total_s"]))
        if res["cost"]["total_s"] > LIMIT_S:
            raise SystemExit("over the cost limit of %.0f s: the final run doesn't start" % LIMIT_S)
    elif a.cmd == "final":
        p = picked(a)
        if p["cost"]["total_s"] > LIMIT_S or p["twin_commit"] != bw.code_state(pt.ROOT)["twin_commit"]:
            raise SystemExit("over the cost limit, or the screen ran at another commit")
        pt.run(args_for(a, "final"), final_copies(tuple(p["pick"])), "predictive_timing_low_final", __file__)
    else:
        out = os.path.join(a.out, "score.json")
        if os.path.exists(out):
            raise SystemExit("scored already: %s" % out)
        copies = final_copies(tuple(picked(a)["pick"]))
        res = score(pt.load(args_for(a, "final"), copies)[0], copies[2])
        pt.write(out, res)
        for c, v in res["suppression"].items():
            print("%-9s suppression %5.1f [%.1f, %.1f]  power %5.2f %%" % (
                c, v["whole"]["mean"], *v["whole"]["ci95"], res["power_pct"][c]["mean"]))
        for c, v in res["contrasts"].items():
            print("%-17s %+5.1f [%+.1f, %+.1f]" % (c, v["whole"]["mean"], *v["whole"]["ci95"]))
        print("verdict: %s %s; late against blind: %s" % (res["verdict"], res["lost_to"], res["late_against_blind"]))


if __name__ == "__main__":
    main()
