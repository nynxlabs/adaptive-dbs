# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Does a plain on-off controller that reads beta itself beat steady and blind stimulation of the same power?
On the twin, under beta bursts, at about a fifth of open-loop power. A follow-up of ``predictive_timing_low.py``,
whose on-time pulses were told the burst times. This controller isn't.

    P=twin/.venv/bin/python; S=twin/studies/onoff_low_power.py
    $P -I $S plan   --out DIR    # the drives and the fixed patterns; no simulation
    $P -I $S tune   --out DIR    # seeds 500-509, the shipped burst signals, 12 s: 12 controllers, 6 blind rhythms, off
    $P -I $S choose --out DIR    # one controller and one rhythm -> DIR/pick.json; the cost check
    $P -I $S first  --out DIR    # seeds 520-559, a new burst signal each, 20 s: off, the controller, on-time pulses
    $P -I $S second --out DIR    # the same seeds: the controller's constant, its blind rhythm, its blind replay
    $P -I $S score  --out DIR    # once
    $P -I $S look   --out DIR    # afterwards: how well the readings and the amplitudes follow the bursts

**The controller.** Every 20 ms: band-pass the circuit's LFP at 21-29 Hz (first-order Butterworth, one pass, past
samples only), rectify, average the last 40 ms. Above ``on`` it switches on, below ``off`` it switches off, never before
the shortest on or off time is over. It acts one call (20 ms) after the reading. The amplitude then moves to 1.5 or 0 mA
at Fleming's 12 mA/s. It never sees the drive.

The run loop, checkpoints, pulses, power and the scored beta reading (the script's own) are ``predictive_timing.py``'s.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys

import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predictive_timing as pt
import predictive_timing_low as low
from predictive_timing import bw, sig

PEAK_MA = 1.5
OPEN_LOOP_MA2 = 2.5 ** 2
TARGET_MA2 = 0.192 * OPEN_LOOP_MA2              # the on-time pulses' power in the study before this one
# ---- the reading
FS_HZ, PER_CALL, BAND_HZ, SMOOTH = 2000.0, 40, (21.0, 29.0), 80      # SMOOTH: samples, 40 ms
UNIT_MV = 2.49e-4                               # its mean without DBS, from the clinical rules' burst calibration (seeds 470-479)
# ---- tuning
FAMILIES = {"single": dict(ratio=1.0, min_on=5, min_off=5, on=(0.35, 0.55, 0.8, 1.1)),     # on: thresholds in UNIT_MV
            "band": dict(ratio=0.5, min_on=5, min_off=5, on=(0.5, 0.8, 1.15, 1.6)),        # off: ratio x on
            "hold": dict(ratio=1.0, min_on=15, min_off=5, on=(0.45, 0.7, 1.0, 1.4))}      # min_*: calls of 20 ms
BLIND = ((PEAK_MA, 10), (PEAK_MA, 15), (PEAK_MA, 20), (PEAK_MA, 30), (1.4, 20), (1.6, 20))    # peak, period in calls
TUNE = dict(seeds=range(500, 510), calls=600)
SCORED = dict(seeds=range(520, 560), calls=1000)
FIRST, SECOND = ("off", "onoff", "on_time"), ("constant", "blind", "replay")
CONTRASTS = (("onoff", "constant"), ("onoff", "blind"), ("onoff", "replay"), ("replay", "blind"),
             ("replay", "constant"), ("blind", "constant"), ("on_time", "onoff"))
LIMIT_S = 4.25 * 3600                           # all three runs, GPU seconds


# ---------------------------------------------------------------- the drives


@functools.cache
def new_signal(seed):
    """(times_ms, high?) of a new burst signal made like the shipped ten: bursts of 100 ms (49 %) or 600 to 1000 ms
    (evenly), in random order, 300 ms apart, the first one at 6100 ms."""
    rng = np.random.default_rng([seed, 20261227])
    n = 120
    burst = np.where(rng.random(n) < 0.49, 100.0, np.round(rng.uniform(600.0, 1000.0, n)))
    t = 6100.0 + np.concatenate([[0.0], np.cumsum(np.stack([burst, np.full(n, 300.0)], axis=1).ravel())])
    return t, np.arange(len(t)) % 2 == 0


def new_drive(seed, end):
    t, high = new_signal(seed)
    if t[-1] < end:
        raise SystemExit("the burst signal ends too early")
    return np.concatenate([[0.0], t]), bw.HIGH_NA - sig.SCALE_NA * ~np.concatenate([[True], high])


def drive_of(seed):
    return new_drive if seed >= SCORED["seeds"][0] else pt.shipped_drive       # later studies' seeds get new ones too


def high_at(seed, ms):
    t, v = drive_of(seed)(seed, float(np.max(ms)))
    return v[np.searchsorted(t, np.asarray(ms) + 1e-6, side="right") - 1] > bw.HIGH_NA - sig.SCALE_NA / 2


def call_ms(n):
    return bw.SS_MS + pt.dbs.ONSET_AFTER_SS_MS + pt.dbs.PERIOD_MS * np.arange(n)


# ---------------------------------------------------------------- the controller


class Reader:
    """Beta of every copy's LFP: causal band-pass, rectified, mean of the last 40 ms."""

    def __init__(self, copies):
        self.sos = butter(1, BAND_HZ, btype="bandpass", fs=FS_HZ, output="sos")
        self.zi, self.tail = np.zeros((len(self.sos), copies, 2)), np.zeros((copies, SMOOTH))

    def push(self, lfp):
        y, self.zi = sosfilt(self.sos, lfp, axis=-1, zi=self.zi)
        self.tail = np.concatenate([self.tail, np.abs(y)], axis=1)[:, -SMOOTH:]
        return self.tail.mean(axis=1)


class Switch:
    """The on-off rule for many copies: ``step(reading)`` -> amplitudes for the next 20 ms."""

    def __init__(self, on, off, min_on, min_off):
        self.t_on, self.t_off, self.min_on, self.min_off = (np.asarray(x, float) for x in (on, off, min_on, min_off))
        n = len(self.t_on)
        self.is_on, self.held, self.amp = np.zeros(n, bool), np.full(n, 1e9), np.zeros(n)

    def step(self, reading):
        self.held = self.held + 1
        up = ~self.is_on & (reading > self.t_on) & (self.held >= self.min_off)
        down = self.is_on & (reading < self.t_off) & (self.held >= self.min_on)
        self.is_on = (self.is_on | up) & ~down
        self.held = np.where(up | down, 0.0, self.held)
        self.amp = np.where(self.is_on, np.minimum(self.amp + pt.STEP_MA, PEAK_MA), np.maximum(self.amp - pt.STEP_MA, 0.0))
        return self.amp


def switch_for(rules):
    """A ``Switch`` from rule dicts: on (UNIT_MV), ratio, min_on, min_off."""
    on = np.array([r["on"] for r in rules]) * UNIT_MV
    return Switch(on, on * [r["ratio"] for r in rules], [r["min_on"] for r in rules], [r["min_off"] for r in rules])


class Policy:
    """What ``pt.run`` asks for amplitudes. ``rules``: {row: rule} for the plan's NaN rows. Reads every copy's LFP, so
    the other rows' readings are on record too; decides on the reading of one call before."""
    RECORDS = ("reading",)

    def __init__(self, copies, rules):
        self.rows, self.rules = np.array(sorted(rules), int), [rules[i] for i in sorted(rules)]
        self.reader, self.switch = Reader(copies), switch_for(self.rules)
        self.now = self.before = np.zeros(copies)
        self.lead = None

    def describe(self):
        return dict(rows=self.rows.tolist(), rules=self.rules, band=BAND_HZ, smooth=SMOOTH, unit=UNIT_MV)

    def observe(self, lfp):
        if self.lead is None:
            self.lead = np.array(lfp)
        self.before, self.now = self.now, self.reader.push(lfp)

    def act(self, k, plan, rec):
        """``reading`` at k is the one this call's decision used."""
        out = np.array(plan)
        rec["reading"][:, k] = self.before
        if len(self.rows):
            out[self.rows] = self.switch.step(self.before[self.rows])
        return out

    def state(self):
        s = self.switch
        return dict(zi=self.reader.zi, tail=self.reader.tail, now=self.now, before=self.before, lead=self.lead,
                    is_on=s.is_on, held=s.held, amp=s.amp)

    def restore(self, z):
        self.reader.zi, self.reader.tail, self.now, self.before, self.lead = (z[m] for m in ("zi", "tail", "now", "before", "lead"))
        self.switch.is_on, self.switch.held, self.switch.amp = z["is_on"], z["held"], z["amp"]

    def extras(self):
        return dict(lead=self.lead)


# ---------------------------------------------------------------- the fixed patterns


@functools.cache
def weights(n):
    return pt.pulse_weights(n)


def last(n):
    """Power is matched over calls [0, last): the ones the scored readings cover."""
    return n - pt.READ_LAG_CALLS


def power(amp):
    k1 = last(len(amp))
    return pt.power(amp[:k1], weights(len(amp))[:k1])


def rhythm(cand, seed, target, n):
    """(amplitude per call, peak): on and off with ``cand``'s period from call 0 on, the phase drawn from the seed, with
    power ``target``. The peak stays at its nominal value: the power is met by the on-time, whose whole calls vary by one
    from period to period. The last 1 % or so is a hair on the peak."""
    nominal, period = cand
    phase = int(np.random.default_rng([seed, period]).integers(period))
    k, k1, w = np.arange(n) + phase, last(n), weights(n)[:last(n)] / weights(n)[:last(n)].sum()
    cycle, cycles = k // period, (n + phase) // period + 1
    mean_on = np.arange(cycles, period * cycles + 1) / cycles       # on-calls per period, averaged over the run
    calls_on = np.floor((cycle + 1) * mean_on[:, None] + 1e-9) - np.floor(cycle * mean_on[:, None] + 1e-9)
    on = k % period < calls_on
    got = low.ramped_rows(on, np.full(len(on), nominal))[:, :k1] ** 2 @ w
    row = on[[np.argmin(np.abs(got - target))]]
    lo, hi = 0.0, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if (low.ramped_rows(row, np.array([mid]))[:, :k1] ** 2 @ w)[0] < target:
            lo = mid
        else:
            hi = mid
    return low.ramped_rows(row, np.array([hi]))[0], hi


def rule_name(family, level):
    return "%s@%g" % (family, level)


def rule(family, level):
    f = FAMILIES[family]
    return dict(family=family, on=float(level), ratio=f["ratio"], min_on=f["min_on"], min_off=f["min_off"])


def next_seed(s):
    seeds = SCORED["seeds"]
    return seeds[(seeds.index(s) + 1) % len(seeds)]


def assemble(rows, n):
    """(copies for ``pt.run``, policy) from [(condition, seed, amplitudes or a rule)]."""
    plan = np.stack([np.full(n, np.nan) if isinstance(x, dict) else x for _, _, x in rows])
    policy = Policy(len(rows), {i: x for i, (_, _, x) in enumerate(rows) if isinstance(x, dict)})
    return ([(c, s) for c, s, _ in rows], plan, {}), policy


def tune_rows():
    n, rows = TUNE["calls"], []
    for s in TUNE["seeds"]:
        rows.append(("off", s, np.zeros(n)))
        rows += [(low.name_of(c), s, rhythm(c, s, TARGET_MA2, n)[0]) for c in BLIND]
        rows += [(rule_name(f, x), s, rule(f, x)) for f, d in FAMILIES.items() for x in d["on"]]
    return rows


def first_rows(pick):
    n, rows = SCORED["calls"], []
    for s in SCORED["seeds"]:
        told = pt.ramped(pt.runs(high_at(s, call_ms(n))), PEAK_MA, n)
        rows += [("off", s, np.zeros(n)), ("onoff", s, pick["rule"]), ("on_time", s, told)]
    return rows


def second_rows(pick, played):
    """``played``: {seed: the controller's amplitudes in the first run}."""
    n, rows = SCORED["calls"], []
    for s in SCORED["seeds"]:
        target = power(played[s])
        rows += [("constant", s, np.full(n, np.sqrt(target))),
                 ("blind", s, rhythm(tuple(pick["blind"]), s, target, n)[0]),
                 ("replay", s, played[next_seed(s)])]
    return rows


# ---------------------------------------------------------------- the choice and the score


def suppressions(got, seeds, conditions):
    """{part of the run: {condition: % below the same seed's DBS off, one value per seed}}."""
    n = len(got["off", seeds[0]]["amp"])
    scored = np.arange(n) >= pt.READ_LAG_CALLS      # the reading saved with call k covers calls k-9 to k-4, about
    high = {s: high_at(s, call_ms(n) + pt.dbs.PERIOD_MS - 150.0) for s in seeds}
    parts = {"whole": lambda s: scored, "bursts": lambda s: scored & high[s], "gaps": lambda s: scored & ~high[s]}
    return {p: {c: np.array([pt.suppression(got[c, s]["beta_end"], got["off", s]["beta_end"], keep(s)) for s in seeds])
                for c in conditions} for p, keep in parts.items()}


def at_target(levels, powers, supp):
    """(threshold, suppression) where a family's mean power crosses the target, straight lines between levels in log
    threshold; None if it never does. With several crossings, the one at the highest threshold."""
    x, d = np.log(levels), np.asarray(powers) - TARGET_MA2
    for i in range(len(x) - 2, -1, -1):
        if d[i] >= 0 >= d[i + 1] and d[i] > d[i + 1]:
            f = d[i] / (d[i] - d[i + 1])
            return float(np.exp(x[i] + f * (x[i + 1] - x[i]))), float(supp[i] + f * (supp[i + 1] - supp[i]))
    return None


def choose(got):
    """The family with the most suppression at the target power, its threshold there, and the best blind rhythm."""
    seeds = list(TUNE["seeds"])
    names = [low.name_of(c) for c in BLIND] + [rule_name(f, x) for f, d in FAMILIES.items() for x in d["on"]]
    sup = suppressions(got, seeds, names)["whole"]
    pw = {c: np.array([power(got[c, s]["amp"]) for s in seeds]) for c in names}
    fams = {}
    for f, d in FAMILIES.items():
        rows = [rule_name(f, x) for x in d["on"]]
        fams[f] = at_target(d["on"], [pw[c].mean() for c in rows], [sup[c].mean() for c in rows])
    ok = {f: v for f, v in fams.items() if v}
    if not ok:
        raise SystemExit("no controller crosses the target power: stop and report")
    best = max(ok, key=lambda f: ok[f][1])
    blind = max(BLIND, key=lambda c: sup[low.name_of(c)].mean())
    return dict(rule=rule(best, ok[best][0]), blind=list(blind), blind_name=low.name_of(blind),
                families={f: v and dict(on=v[0], suppression=v[1]) for f, v in fams.items()},
                table={c: dict(suppression=pt.interval(sup[c]), power_pct=pt.interval(100 * pw[c] / OPEN_LOOP_MA2)) for c in names})


def cost_s(call_s):
    """GPU seconds of all three runs, from the tuning run's seconds a call; a pause for other work doesn't count.
    A call took about 1.9 s + 0.0125 s a copy in the clinical rules' runs; the scored runs have 120 copies, not 190."""
    slower = (1.9 + 0.0125 * 120) / (1.9 + 0.0125 * 190)
    return (low.SETUP_CALLS + TUNE["calls"] + 2 * (low.SETUP_CALLS + SCORED["calls"]) * slower) * call_s


def score(got):
    seeds = list(SCORED["seeds"])
    conds = FIRST[1:] + SECOND
    sup = suppressions(got, seeds, conds)
    pw = {c: np.array([power(got[c, s]["amp"]) for s in seeds]) for c in conds}
    diff = {"%s-%s" % (a, b): {p: pt.interval(v[a] - v[b]) for p, v in sup.items()} for a, b in CONTRASTS}
    word, lost = low.verdict(diff["onoff-constant"]["whole"], diff["onoff-blind"]["whole"])
    amps = np.stack([got["onoff", s]["amp"] for s in seeds])
    told = np.stack([high_at(s, call_ms(amps.shape[1])) for s in seeds])
    return dict(seeds=seeds, verdict=word, lost_to=lost, following_beta=low.reading(diff["onoff-replay"]["whole"]),
                suppression={c: {p: pt.interval(v[c]) for p, v in sup.items()} for c in conds}, contrasts=diff,
                power_pct={c: pt.interval(100 * p / OPEN_LOOP_MA2) for c, p in pw.items()},
                largest_power_gap_pct={c: float(np.abs(100 * (pw[c] / pw["onoff"] - 1)).max()) for c in ("constant", "blind")},
                controller=dict(time_on=pt.interval((amps > 0).mean(axis=1)),
                                pulses_per_s=pt.interval([len(pt.runs(np.diff(x, prepend=0) > 1e-12)) / (len(x) * pt.PERIOD_S) for x in amps]),
                                mean_mA_drive_high=float(amps[told].mean()), mean_mA_drive_low=float(amps[~told].mean())),
                per_seed_suppression={c: v.tolist() for c, v in sup["whole"].items()})


def auc(x, y):
    """Chance that a call with the drive high gets the higher value: 0.5 is a coin toss."""
    r, n = np.argsort(np.argsort(x)), y.sum()
    return float((r[y].sum() - n * (n - 1) / 2) / (n * (~y).sum()))


def follows(amps, high):
    """Best mean correlation of the amplitudes with the drive over delays of 0 to 0.5 s, and that delay in s. One row per seed."""
    n = high.shape[1]
    r = [np.mean([np.corrcoef(a[q:], h[:n - q])[0, 1] for a, h in zip(amps, high, strict=True)]) for q in range(26)]
    return [float(max(r)), 0.02 * int(np.argmax(r))]


def look(got):
    """Description of a finished run, not part of the score."""
    seeds, n = list(SCORED["seeds"]), SCORED["calls"]
    high = np.stack([high_at(s, call_ms(n)) for s in seeds])

    def share(c, want, calls):
        """Of each stretch with the drive ``want`` that lasts ``calls`` or more: the part spent at 1 mA or more."""
        return float(np.mean([(got[c, s]["amp"][i:j] >= 1.0).mean() for k, s in enumerate(seeds)
                              for i, j in pt.runs(high[k] == want) if j - i >= calls]))
    starts = [np.flatnonzero(np.diff(np.r_[0, np.diff(got["onoff", s]["amp"], prepend=0) > 1e-12]) == 1) for s in seeds]
    return dict(reading_tells_burst_from_gap={c: pt.interval([auc(got[c, s]["reading"][3:], high[k][:n - 3]) for k, s in enumerate(seeds)])
                                              for c in FIRST},      # the reading is about 60 ms late
                follows_the_drive={c: follows([got[c, s]["amp"] for s in seeds], high) for c in ("onoff", "on_time", "replay", "blind")},
                share_at_1mA={c: dict(long_bursts=share(c, True, 25), gaps=share(c, False, 14)) for c in ("onoff", "on_time")},
                switched_on_every_s=[float(x) for x in np.percentile(np.concatenate([np.diff(x) for x in starts]) * pt.PERIOD_S, [25, 50, 75])])


# ---------------------------------------------------------------- the command line


STAGES = ("tune", "first", "second")


def args_for(a, stage):
    n = (TUNE if stage == "tune" else SCORED)["calls"]
    return argparse.Namespace(out=os.path.join(a.out, stage), duration_s=n * pt.PERIOD_S, dtype="f64+cableds",
                              checkpoint_every_s=a.checkpoint_every_s, min_free_gb=10.0, leave_after=0)


def pick_of(a):
    with open(os.path.join(a.out, "pick.json")) as fh:
        p = json.load(fh)
    if p["tune_sha256"] != digest(a, "tune"):
        raise SystemExit("pick.json doesn't belong to this tuning run")
    return p


def digest(a, stage):
    with open(os.path.join(a.out, stage, "table.npz"), "rb") as fh:
        return low.hashlib.sha256(fh.read()).hexdigest()


def rows_of(a, stage):
    if stage == "tune":
        return tune_rows()
    if stage == "first":
        return first_rows(pick_of(a))
    got = load(a, "first")[0]
    return second_rows(pick_of(a), {s: got["onoff", s]["amp"] for s in SCORED["seeds"]})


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
    ruled = [i for i, r in enumerate(rows) if isinstance(r[2], dict)]
    want = {i: r[2] for i, r in enumerate(rows) if i not in ruled}
    if ruled:
        sw = switch_for([rows[i][2] for i in ruled])
        again = np.stack([sw.step(arr["reading"][ruled, k]).copy() for k in range(arr["amp"].shape[1])], axis=1)
        want.update(zip(ruled, again, strict=True))
    if not all(np.array_equal(arr["amp"][i], x) for i, x in want.items()):
        raise SystemExit("the run didn't deliver the amplitudes it should have")
    leads = {}
    for (_, s, _), x in zip(rows, lead, strict=True):
        if np.abs(leads.setdefault(s, x) - x).max() > 1e-3 * np.abs(x).max():
            raise SystemExit("copies of seed %d differ before the first call" % s)
    return {(c, s): {m: v[i] for m, v in arr.items()} for i, (c, s, _) in enumerate(rows)}, meta, leads


def simulate(a, stage):
    now = bw.code_state(pt.ROOT)
    if now["twin_dirty"]:
        raise SystemExit("the code has uncommitted changes")
    if stage != "tune" and pick_of(a)["twin_commit"] != now["twin_commit"]:
        raise SystemExit("the tuning ran at another commit")
    if stage == "second":       # what's spent so far, then this run
        call_s = [load(a, x)[1]["call_s_median"] for x in ("tune", "first")]
        spent = sum((low.SETUP_CALLS + n) * c for n, c in zip((TUNE["calls"], SCORED["calls"]), call_s, strict=True))
        if spent + (low.SETUP_CALLS + SCORED["calls"]) * call_s[1] > LIMIT_S:
            raise SystemExit("over the cost limit: the second run doesn't start")
    rows = rows_of(a, stage)
    copies, policy = assemble(rows, len(call_ms((TUNE if stage == "tune" else SCORED)["calls"])))
    seed = rows[0][1]
    pt.run(args_for(a, stage), copies, "onoff_low_power_" + stage, __file__, drive_of(seed), policy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", *STAGES, "choose", "score", "look"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint-every-s", type=float, default=600.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "plan":
        n = SCORED["calls"]
        for s in SCORED["seeds"]:
            h = high_at(s, call_ms(n))
            print("seed %d: %d bursts, drive high %.0f %% of the time; on-time pulses %.1f %% of open-loop power" % (
                s, len(pt.runs(h)), 100 * h.mean(), 100 * power(pt.ramped(pt.runs(h), PEAK_MA, n)) / OPEN_LOOP_MA2))
        for c in BLIND:
            got = [rhythm(c, s, TARGET_MA2, TUNE["calls"]) for s in TUNE["seeds"]]
            print("%s: peaks %.3f-%.3f mA, lowest amplitude once running %.2f mA" % (
                low.name_of(c), min(p for _, p in got), max(p for _, p in got), min(x[50:].min() for x, _ in got)))
    elif a.cmd == "look":
        res = look({**load(a, "first")[0], **load(a, "second")[0]})
        pt.write(os.path.join(a.out, "look.json"), res)
        print(json.dumps(res, indent=1))
    elif a.cmd in STAGES:
        simulate(a, a.cmd)
    elif a.cmd == "choose":
        got, meta, _ = load(a, "tune")
        res = dict(choose(got), cost_s=cost_s(meta["call_s_median"]), tune_sha256=digest(a, "tune"), twin_commit=meta["twin_commit"])
        pt.write(os.path.join(a.out, "pick.json"), res)
        print("picked %s and %s; all three runs: %.0f GPU-seconds" % (res["rule"], res["blind_name"], res["cost_s"]))
        if res["cost_s"] > LIMIT_S:
            raise SystemExit("over the cost limit of %.0f s: the scored runs don't start" % LIMIT_S)
    else:
        out = os.path.join(a.out, "score.json")
        if os.path.exists(out):
            raise SystemExit("scored already: %s" % out)
        (one, m1, lead1), (two, m2, lead2) = load(a, "first"), load(a, "second")
        if not m1["twin_commit"] == m2["twin_commit"] == pick_of(a)["twin_commit"] == bw.code_state(pt.ROOT)["twin_commit"]:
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
