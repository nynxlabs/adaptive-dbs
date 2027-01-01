# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""An on-off controller that allows for its own effect on beta, against steady and blind stimulation of the same power.
The follow-up of ``onoff_low_power.py``, whose controller lost the bursts because its own pulses lowered the beta it read.

    P=twin/.venv/bin/python; S=twin/studies/onoff_own_effect.py
    $P -I $S fit    --raw RUNS   # offline, from the earlier study's finished runs -> onoff_own_effect_fit.json (committed)
    $P -I $S plan   --out DIR    # the drives; no simulation
    $P -I $S tune   --out DIR    # seeds 560-569, 12 s: 16 controllers, 3 blind rhythms, off
    $P -I $S choose --out DIR    # one controller and one rhythm -> DIR/pick.json; the cost check
    $P -I $S first  --out DIR    # seeds 580-619, 20 s: off, the controller, the first study's controller, told pulses
    $P -I $S second --out DIR    # the same seeds: the controller's constant, its blind rhythm, its blind replay
    $P -I $S score  --out DIR    # once

**The estimate.** Every 20 ms, the log-odds that the hidden drive is high: a fixed weighted sum (``features``) of the last
ten beta readings (``onoff_low_power.Reader``, the newest one call old) and the last ten amplitudes this copy was given, with
products of the two, so the same reading counts for more when stimulation has been on. **The switch** is the first
study's, on the estimate: on above one level, off below another, shortest on and off times, 12 mA/s ramps.

The weights are fitted once by logistic regression with the true burst times as labels, on runs of the first study whose
amplitudes didn't depend on the drive (off, constants, blind rhythms, replays). No controller, tuned or scored, gets a
burst time while it runs, and nothing is fitted on the tuning or scoring seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onoff_low_power as o
from onoff_low_power import bw, low, pt

FIT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "onoff_own_effect_fit.json")
LAGS = 10                                       # 0.2 s of readings and amplitudes: shorter than any gap (0.3 s)
FIT_ROWS = ("off", "constant", "blind", "replay")       # and the tuning run's blind rhythms
SKIP = 25                                       # calls left out of the fit at the start of each run
# ---- tuning: switch settings, and levels of the estimate (log-odds) that bracket the target power in the stand-in
FAMILIES = {"quick": dict(band=1.0, min_on=5, min_off=5, on=(0.6, 0.82, 1.02, 1.25)),       # band: off = on - band
            "wide": dict(band=1.5, min_on=5, min_off=10, on=(0.95, 1.18, 1.36, 1.6)),        # min_*: calls of 20 ms
            "steady": dict(band=1.5, min_on=15, min_off=5, on=(1.05, 1.33, 1.58, 1.9)),
            "long": dict(band=1.0, min_on=25, min_off=10, on=(0.7, 1.15, 1.55, 2.0))}
BLIND = ((1.5, 25), (1.5, 30), (1.5, 40))       # periods 0.5, 0.6, 0.8 s: around the pick of both studies before
TUNE = dict(seeds=range(560, 570), calls=600)
SCORED = dict(seeds=range(580, 620), calls=1000)
FIRST_RULE = dict(kind="reading", family="hold", on=0.9682817252319629, ratio=1.0, min_on=15, min_off=5)    # its pick.json
FIRST, SECOND = ("off", "smart", "old", "told"), ("constant", "blind", "replay")
CONTRASTS = (("smart", "constant"), ("smart", "blind"), ("smart", "replay"), ("smart", "old"), ("told", "smart"),
             ("told", "blind"), ("old", "blind"), ("replay", "blind"), ("blind", "constant"))
WIDTH = {"tune": 200, "first": 160, "second": 120}
LIMIT_S = 4.5 * 3600                            # all three runs, GPU seconds


# ---------------------------------------------------------------- the estimate


def log_reading(r):
    return np.log(np.asarray(r) / o.UNIT_MV + 0.02)


def features(R, A):
    """(rows, 47). ``R``: log readings, ``A``: amplitudes in mA, both (rows, LAGS) with the newest first."""
    lately, before = A[:, 0:4].mean(axis=1, keepdims=True), A[:, 4:8].mean(axis=1, keepdims=True)
    return np.concatenate([np.ones((len(R), 1)), R, A, A ** 2, R[:, :8] * lately, R[:, :8] * before], axis=1)


def history(x, newest):
    """(calls, LAGS) of a series: at call k its values at k-newest, k-newest-1, ...; 0 before the start."""
    p = np.concatenate([np.zeros(LAGS + newest), x])
    k = np.arange(len(x))[:, None] + LAGS + newest
    return p[k - newest - np.arange(LAGS)]


def estimate(reading, amp, w):
    """The log-odds at every call of one run. ``reading[k]`` is what call k decides on; ``amp`` up to call k-1 counts."""
    r = log_reading(reading)
    r[0] = 0.0                                   # nothing has been read yet: the mean without DBS
    return features(history(r, 0), history(amp, 1)) @ w


def logistic(X, y, ridge=3.0, steps=12):
    m, s = X.mean(axis=0), X.std(axis=0)
    m[0], s[0] = 0.0, 1.0
    Z, w = (X - m) / s, np.zeros(X.shape[1])
    keep = np.r_[0.0, np.full(X.shape[1] - 1, ridge)]
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Z @ w))
        w -= np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + np.diag(keep), Z.T @ (p - y) + keep * w)
    out = w / s
    out[0] -= (w[1:] * m[1:] / s[1:]).sum()
    return out


def spent_runs(raw):
    """[(condition, seed, amplitudes, readings, drive high?)] of the first study's runs."""
    out = []
    for f in ("tune", "first", "second"):
        with np.load(os.path.join(raw, f, "table.npz")) as z:
            for name, amp, read in zip(z["labels"], z["amp"], z["reading"], strict=True):
                c, s = str(name).rsplit("/", 1)
                out.append((c, int(s), amp, read, o.high_at(int(s), o.call_ms(len(amp)))))
    return out


def fit(raw):
    rows = spent_runs(raw)
    free = [r for r in rows if r[0] in FIT_ROWS or r[0].startswith("blind@")]

    def weights(runs):
        X = np.concatenate([features(history(np.r_[0.0, log_reading(r[1:])], 0), history(a, 1))[SKIP:] for _, _, a, r, _ in runs])
        return logistic(X, np.concatenate([h[SKIP:] for *_, h in runs]).astype(float))
    half = weights([r for r in free if r[1] < 540])          # held out: seeds 540-559
    held = {}
    for c in ("off", "constant", "blind", "replay", "onoff", "on_time"):
        got = [(o.auc(estimate(r, a, half)[SKIP:], h[SKIP:]), o.auc(r[SKIP:], h[SKIP:])) for x, s, a, r, h in rows if x == c and s >= 540]
        held[c] = dict(estimate=float(np.mean([g[0] for g in got])), reading_alone=float(np.mean([g[1] for g in got])))
    files = {f: hashlib.sha256(open(os.path.join(raw, f, "table.npz"), "rb").read()).hexdigest() for f in ("tune", "first", "second")}
    return dict(weights=weights(free).tolist(), lags=LAGS, runs=len(free), seeds=sorted({r[1] for r in free}), held_out_auc=held, raw_sha256=files)


def fitted():
    with open(FIT_FILE) as fh:
        return np.array(json.load(fh)["weights"])


# ---------------------------------------------------------------- the controllers in the loop


class Policy:
    """What ``pt.run`` asks for amplitudes: ``onoff_low_power.Policy`` with an estimate. ``rules``: {row: rule};
    kind "estimate" switches on the log-odds, "reading" is the first study's controller."""
    RECORDS = ("reading",)

    def __init__(self, copies, rules):
        self.rows, self.rules = np.array(sorted(rules), int), [rules[i] for i in sorted(rules)]
        self.w, self.reader, self.switch = fitted(), o.Reader(copies), switch_for(self.rules)
        self.smart = np.array([r["kind"] == "estimate" for r in self.rules], bool)
        self.now = self.before = np.zeros(copies)
        self.R, self.A = np.zeros((copies, LAGS)), np.zeros((copies, LAGS))
        self.lead = None

    def describe(self):
        return dict(rows=self.rows.tolist(), rules=self.rules, weights=self.w.tolist(), band=o.BAND_HZ, smooth=o.SMOOTH, unit=o.UNIT_MV)

    def observe(self, lfp):
        if self.lead is None:
            self.lead = np.array(lfp)
        self.before, self.now = self.now, self.reader.push(lfp)

    def act(self, k, plan, rec):
        """``reading`` at k is the newest one this call's decision used."""
        out = np.array(plan)
        rec["reading"][:, k] = self.before
        self.R = np.concatenate([(log_reading(self.before) if k else np.zeros(len(out)))[:, None], self.R[:, :-1]], axis=1)
        if len(self.rows):
            est = features(self.R[self.rows], self.A[self.rows]) @ self.w
            out[self.rows] = self.switch.step(np.where(self.smart, est, self.before[self.rows]))
        self.A = np.concatenate([out[:, None], self.A[:, :-1]], axis=1)
        return out

    def state(self):
        s = self.switch
        return dict(zi=self.reader.zi, tail=self.reader.tail, now=self.now, before=self.before, lead=self.lead, R=self.R, A=self.A,
                    is_on=s.is_on, held=s.held, amp=s.amp)

    def restore(self, z):
        self.reader.zi, self.reader.tail = z["zi"], z["tail"]
        self.now, self.before, self.lead, self.R, self.A = (z[m] for m in ("now", "before", "lead", "R", "A"))
        self.switch.is_on, self.switch.held, self.switch.amp = z["is_on"], z["held"], z["amp"]

    def extras(self):
        return dict(lead=self.lead)


def switch_for(rules):
    on = [r["on"] * (o.UNIT_MV if r["kind"] == "reading" else 1.0) for r in rules]
    off = [x * r["ratio"] if r["kind"] == "reading" else x - r["band"] for x, r in zip(on, rules, strict=True)]
    return o.Switch(on, off, [r["min_on"] for r in rules], [r["min_off"] for r in rules])


def replayed(rule, reading, amp):
    """The amplitudes ``rule`` calls for, given one run's saved readings and the amplitudes it had been given."""
    x = estimate(reading, amp, fitted()) if rule["kind"] == "estimate" else reading
    sw = switch_for([rule])
    return np.array([sw.step(np.array([v]))[0] for v in x])


# ---------------------------------------------------------------- the runs


def rule(family, level):
    f = FAMILIES[family]
    return dict(kind="estimate", family=family, on=float(level), band=f["band"], min_on=f["min_on"], min_off=f["min_off"])


def assemble(rows, n):
    plan = np.stack([np.full(n, np.nan) if isinstance(x, dict) else x for _, _, x in rows])
    return ([(c, s) for c, s, _ in rows], plan, {}), Policy(len(rows), {i: x for i, (_, _, x) in enumerate(rows) if isinstance(x, dict)})


def tune_rows():
    n, rows = TUNE["calls"], []
    for s in TUNE["seeds"]:
        rows.append(("off", s, np.zeros(n)))
        rows += [(low.name_of(c), s, o.rhythm(c, s, o.TARGET_MA2, n)[0]) for c in BLIND]
        rows += [(o.rule_name(f, x), s, rule(f, x)) for f, d in FAMILIES.items() for x in d["on"]]
    return rows


def first_rows(pick):
    n, rows = SCORED["calls"], []
    for s in SCORED["seeds"]:
        told = pt.ramped(pt.runs(o.high_at(s, o.call_ms(n))), o.PEAK_MA, n)
        rows += [("off", s, np.zeros(n)), ("smart", s, pick["rule"]), ("old", s, FIRST_RULE), ("told", s, told)]
    return rows


def next_seed(s):
    seeds = SCORED["seeds"]
    return seeds[(seeds.index(s) + 1) % len(seeds)]


def second_rows(pick, played):
    """``played``: {seed: the controller's amplitudes in the first run}."""
    n, rows = SCORED["calls"], []
    for s in SCORED["seeds"]:
        target = o.power(played[s])
        rows += [("constant", s, np.full(n, np.sqrt(target))),
                 ("blind", s, o.rhythm(tuple(pick["blind"]), s, target, n)[0]), ("replay", s, played[next_seed(s)])]
    return rows


# ---------------------------------------------------------------- the choice and the score


def at_target(levels, powers, supp):
    """(level, suppression) where a family's mean power crosses the target, straight lines between levels; None if it
    never does. With several crossings, the one at the highest level."""
    d = np.asarray(powers) - o.TARGET_MA2
    for i in range(len(d) - 2, -1, -1):
        if d[i] >= 0 >= d[i + 1] and d[i] > d[i + 1]:
            f = d[i] / (d[i] - d[i + 1])
            return float(levels[i] + f * (levels[i + 1] - levels[i])), float(supp[i] + f * (supp[i + 1] - supp[i]))
    return None


def choose(got):
    """The switch setting with the most suppression at the target power, its level there, and the best blind rhythm."""
    seeds = list(TUNE["seeds"])
    names = [low.name_of(c) for c in BLIND] + [o.rule_name(f, x) for f, d in FAMILIES.items() for x in d["on"]]
    sup = o.suppressions(got, seeds, names)["whole"]
    pw = {c: np.array([o.power(got[c, s]["amp"]) for s in seeds]) for c in names}
    fams = {f: at_target(d["on"], [pw[o.rule_name(f, x)].mean() for x in d["on"]], [sup[o.rule_name(f, x)].mean() for x in d["on"]])
            for f, d in FAMILIES.items()}
    ok = {f: v for f, v in fams.items() if v}
    if not ok:
        raise SystemExit("no controller crosses the target power: stop and report")
    best, blind = max(ok, key=lambda f: ok[f][1]), max(BLIND, key=lambda c: sup[low.name_of(c)].mean())
    return dict(rule=rule(best, ok[best][0]), blind=list(blind), blind_name=low.name_of(blind),
                families={f: v and dict(on=v[0], suppression=v[1]) for f, v in fams.items()},
                table={c: dict(suppression=pt.interval(sup[c]), power_pct=pt.interval(100 * pw[c] / o.OPEN_LOOP_MA2)) for c in names})


def call_s(a, stage):
    with open(os.path.join(a.out, stage, "table.json")) as fh:
        return json.load(fh)["call_s_median"]


def forecast_s(done):
    """GPU seconds of all three runs from the finished ones' median seconds a call ({run: seconds}); pauses don't count.
    A run still to come goes at the slowest pace seen, scaled to its copies: 2.6 s at 120 and 3.5 s at 190 before."""
    def size(x):
        return 1.06 + 0.0128 * WIDTH[x]
    pace, calls = max(v / size(x) for x, v in done.items()), dict(tune=TUNE["calls"], first=SCORED["calls"], second=SCORED["calls"])
    return sum((low.SETUP_CALLS + calls[x]) * done.get(x, pace * size(x)) for x in WIDTH)


def score(got):
    seeds, conds = list(SCORED["seeds"]), FIRST[1:] + SECOND
    sup = o.suppressions(got, seeds, conds)
    pw = {c: np.array([o.power(got[c, s]["amp"]) for s in seeds]) for c in conds}
    diff = {"%s-%s" % (a, b): {p: pt.interval(v[a] - v[b]) for p, v in sup.items()} for a, b in CONTRASTS}
    word, lost = low.verdict(diff["smart-constant"]["whole"], diff["smart-blind"]["whole"])
    n = SCORED["calls"]
    high, w = {s: o.high_at(s, o.call_ms(n)) for s in seeds}, fitted()

    return dict(seeds=seeds, verdict=word, lost_to=lost, following_beta=low.reading(diff["smart-replay"]["whole"]),
                suppression={c: {p: pt.interval(v[c]) for p, v in sup.items()} for c in conds}, contrasts=diff,
                power_pct={c: pt.interval(100 * p / o.OPEN_LOOP_MA2) for c, p in pw.items()},
                largest_power_gap_pct={c: float(np.abs(100 * (pw[c] / pw["smart"] - 1)).max()) for c in ("constant", "blind")},
                follows_the_drive={c: o.follows([got[c, s]["amp"] for s in seeds], np.stack([high[s] for s in seeds])) for c in ("smart", "old", "told", "replay", "blind")},
                auc=dict(estimate=pt.interval([o.auc(estimate(got["smart", s]["reading"], got["smart", s]["amp"], w)[SKIP:], high[s][SKIP:]) for s in seeds]),
                         reading_alone=pt.interval([o.auc(got["smart", s]["reading"][SKIP:], high[s][SKIP:]) for s in seeds])),
                per_seed_suppression={c: v.tolist() for c, v in sup["whole"].items()})


# ---------------------------------------------------------------- the command line


def args_for(a, stage):
    n = (TUNE if stage == "tune" else SCORED)["calls"]
    return argparse.Namespace(out=os.path.join(a.out, stage), duration_s=n * pt.PERIOD_S, dtype="f64+cableds",
                              checkpoint_every_s=a.checkpoint_every_s, min_free_gb=10.0, leave_after=0)


def rows_of(a, stage):
    if stage == "tune":
        return tune_rows()
    if stage == "first":
        return first_rows(o.pick_of(a))
    got = load(a, "first")[0]
    return second_rows(o.pick_of(a), {s: got["smart", s]["amp"] for s in SCORED["seeds"]})


def load(a, stage):
    """({(condition, seed): record}, meta, {seed: LFP before the first call}) of a finished run, after checking it: one
    clean commit, the fixed patterns as planned, and the controllers' amplitudes the ones their readings call for."""
    rows, out = rows_of(a, stage), os.path.join(a.out, stage)
    with open(os.path.join(out, "table.json")) as fh:
        meta = json.load(fh)
    with np.load(os.path.join(out, "table.npz")) as z:
        names, arr, lead = [str(x) for x in z["labels"]], {m: z[m] for m in pt.REC + Policy.RECORDS}, z["lead"]
    if meta["twin_dirty"] or meta["code_changed_during_run"]:
        raise SystemExit("the run's code wasn't one clean commit")
    if names != ["%s/%d" % (c, s) for c, s, _ in rows] or not all(np.isfinite(v).all() for v in arr.values()):
        raise SystemExit("the run holds other copies, or values that aren't numbers")
    leads = {}
    for i, (_, s, x) in enumerate(rows):
        want = replayed(x, arr["reading"][i], arr["amp"][i]) if isinstance(x, dict) else x
        if not np.array_equal(arr["amp"][i], want):
            raise SystemExit("%s didn't deliver the amplitudes it should have" % names[i])
        if np.abs(leads.setdefault(s, lead[i]) - lead[i]).max() > 1e-3 * np.abs(lead[i]).max():
            raise SystemExit("copies of seed %d differ before the first call" % s)
    return {(c, s): {m: v[i] for m, v in arr.items()} for i, (c, s, _) in enumerate(rows)}, meta, leads


def simulate(a, stage):
    now = bw.code_state(pt.ROOT)
    if now["twin_dirty"]:
        raise SystemExit("the code has uncommitted changes")
    if stage != "tune":
        if o.pick_of(a)["twin_commit"] != now["twin_commit"]:
            raise SystemExit("the tuning ran at another commit")
        total = forecast_s({x: call_s(a, x) for x in list(WIDTH)[:list(WIDTH).index(stage)]})
        if total > LIMIT_S:
            raise SystemExit("over the cost limit of %.0f s (%.0f s): this run doesn't start" % (LIMIT_S, total))
    rows = rows_of(a, stage)
    copies, policy = assemble(rows, (TUNE if stage == "tune" else SCORED)["calls"])
    pt.run(args_for(a, stage), copies, "onoff_own_effect_" + stage, __file__, o.drive_of(rows[0][1]), policy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("fit", "plan", "tune", "first", "second", "choose", "score"))
    ap.add_argument("--out")
    ap.add_argument("--raw", help="fit: the first study's runs/onoff-low-power")
    ap.add_argument("--checkpoint-every-s", type=float, default=600.0)
    a = ap.parse_args()
    if a.cmd == "fit":
        res = fit(a.raw)
        pt.write(FIT_FILE, res)
        print(json.dumps(res["held_out_auc"], indent=1))
        return
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "plan":
        for part in (TUNE, SCORED):
            n = part["calls"]
            share = [o.high_at(s, o.call_ms(n)).mean() for s in part["seeds"]]
            told = [100 * o.power(pt.ramped(pt.runs(o.high_at(s, o.call_ms(n))), o.PEAK_MA, n)) / o.OPEN_LOOP_MA2 for s in part["seeds"]]
            print("seeds %d-%d: drive high %.0f-%.0f %% of the time, told pulses %.1f %% of open-loop power (%.1f-%.1f)" % (
                part["seeds"][0], part["seeds"][-1], 100 * min(share), 100 * max(share), np.mean(told), min(told), max(told)))
    elif a.cmd in WIDTH:
        simulate(a, a.cmd)
    elif a.cmd == "choose":
        got, meta, _ = load(a, "tune")
        res = dict(choose(got), cost_s=forecast_s(dict(tune=meta["call_s_median"])), tune_sha256=o.digest(a, "tune"), twin_commit=meta["twin_commit"])
        pt.write(os.path.join(a.out, "pick.json"), res)
        print("picked %s and %s; all three runs: %.0f GPU-seconds" % (res["rule"], res["blind_name"], res["cost_s"]))
        if res["cost_s"] > LIMIT_S:
            raise SystemExit("over the cost limit of %.0f s: the scored runs don't start" % LIMIT_S)
    else:
        out = os.path.join(a.out, "score.json")
        if os.path.exists(out):
            raise SystemExit("scored already: %s" % out)
        (one, m1, lead1), (two, m2, lead2) = load(a, "first"), load(a, "second")
        if not m1["twin_commit"] == m2["twin_commit"] == o.pick_of(a)["twin_commit"] == bw.code_state(pt.ROOT)["twin_commit"]:
            raise SystemExit("the runs and this scoring aren't at one commit")
        if any(np.abs(lead1[s] - lead2[s]).max() > 1e-3 * np.abs(lead1[s]).max() for s in lead1):
            raise SystemExit("the two runs start from different states")
        res = score({**one, **two})
        pt.write(out, res)
        for c, v in res["suppression"].items():
            print("%-9s suppression %5.1f [%.1f, %.1f]  power %5.2f %%" % (
                c, v["whole"]["mean"], *v["whole"]["ci95"], res["power_pct"][c]["mean"]))
        for c, v in res["contrasts"].items():
            print("%-17s %+5.1f [%+.1f, %+.1f]" % (c, v["whole"]["mean"], *v["whole"]["ci95"]))
        print("verdict: %s %s; against its replay: %s" % (res["verdict"], res["lost_to"], res["following_beta"]))


if __name__ == "__main__":
    main()
