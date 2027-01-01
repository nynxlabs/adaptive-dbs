# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The final run of ``predictive_timing_low.py`` once more, with the LFP kept this time, to read beta over 13-35 Hz too.

    P=twin/.venv/bin/python; S=twin/studies/timing_lfp.py
    $P -I $S run    --first DIR --out DIR     # DIR/final of the first run; stops at the first call that differs from it
    $P -I $S verify --first DIR --out DIR     # every number of the two runs, once more from the files -> same.json
    $P -I $S score  --first DIR --out DIR     # 13-35 Hz beside 21-29 Hz -> band.json

Nothing of the first run is edited: its patterns, seeds, batch and stepping are imported. The loop hands the LFP back
after every call anyway; ``recording`` writes it to ``lfp.npy`` (copies, samples at 2 kHz, mV, float32; ``pre_lfp.npy``
before the first call). A stopped run goes on with the same command: calls after its checkpoint are written again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predictive_timing as pt
import predictive_timing_low as low
from predictive_timing import bw, sig

PICK = (1.5, 30)          # the first run's pick.json: 1.5 mA, 0.6 s
PER_CALL, FS_HZ = 40, 2000.0          # LFP samples in 20 ms, and a second
BANDS, PARTS = {"13-35": (13.0, 35.0), "21-29": (21.0, 29.0)}, ("whole", "bursts", "gaps")
LIMIT_S = 3 * 3600.0      # GPU seconds; over this the run stops and we report the number
TIMED_CALLS = 100
TOLERANCE = 5e-3          # of a copy's mean reading. The LFP is kept in float32: 0.0008 on the burst study's files, 0.47 if one call late


def first_run(folder):
    """{labels, planned, amp, beta_end} of the first run."""
    with np.load(os.path.join(folder, "table.npz")) as z:
        return {k: z[k] for k in z.files}


def same_plan(copies, want):
    labels, plan, _ = copies
    return ["%s/%d" % c for c in labels] == [str(x) for x in want["labels"]] and np.array_equal(plan, want["planned"])


def recording(loop_class, out, want):
    """``loop_class`` that writes each call's LFP to ``out`` and refuses the first call that isn't the first run's."""
    calls = want["beta_end"].shape[1]

    class Recording(loop_class):
        def start(self):
            obs = super().start()
            os.makedirs(out, exist_ok=True)
            np.save(os.path.join(out, "pre_lfp.npy"), np.asarray(obs["lfp"], np.float32))
            np.lib.format.open_memmap(os.path.join(out, "lfp.npy"), "w+", np.float32,
                                      (len(obs["lfp"]), calls * PER_CALL)).flush()
            return obs

        def step(self, amplitudes_mA):
            if not hasattr(self, "kept"):            # also after a checkpoint, where start() doesn't run
                self.kept, self.clock = np.load(os.path.join(out, "lfp.npy"), mmap_mode="r+"), [time.time()]
            k = self.k
            obs = super().step(amplitudes_mA)
            if not np.array_equal(obs["beta"], want["beta_end"][:, k]) or not np.array_equal(obs["amplitude"], want["amp"][:, k]):
                raise SystemExit("stop: call %d isn't the first run's (%d of %d copies differ)" % (
                    k, int(np.sum(obs["beta"] != want["beta_end"][:, k])), len(obs["beta"])))
            self.kept[:, k * PER_CALL:(k + 1) * PER_CALL] = obs["lfp"]
            self.kept.flush()
            self.clock.append(time.time())
            if len(self.clock) == TIMED_CALLS + 1:
                s = float(np.median(np.diff(self.clock))) * (low.SETUP_CALLS + calls)
                print("equal to the first run so far; the whole run takes about %.2f GPU-hours" % (s / 3600), flush=True)
                if s > LIMIT_S:
                    raise SystemExit("stop: over %g GPU-hours" % (LIMIT_S / 3600))
            return obs
    return Recording


def readings(pre, lfp):
    """The circuit's own beta reading after every call, (copies, calls), worked out from a saved LFP as
    ``ClosedLoop._obs`` does. If it gives the saved readings, the LFP is theirs and sits at the right time."""
    from fleming_twin import batch
    x = np.concatenate([np.zeros((len(pre), 1)), pre, lfp], axis=1).astype(float)      # sample 0 is the script's placeholder
    return np.stack([batch.beta_arv(x[:, batch.script_stream_index(k + 1)]) for k in range(lfp.shape[1] // PER_CALL)], axis=1)


def verify(first, out):
    """Every saved number of the two runs, the LFP's shape and values, and the readings worked out from the LFP."""
    a, b = first_run(first), first_run(out)
    lfp = np.load(os.path.join(out, "lfp.npy"), mmap_mode="r")
    pre = np.load(os.path.join(out, "pre_lfp.npy"))
    with open(os.path.join(out, "table.json")) as fh:
        meta = json.load(fh)
    same = {k: bool(np.array_equal(a[k], b[k])) for k in sorted(set(a) | set(b)) if k in a and k in b}
    n, calls = a["beta_end"].shape
    whole = lfp.shape == (n, calls * PER_CALL) and bool(np.isfinite(lfp).all()) and bool(np.ptp(lfp, axis=1).min() > 0) \
        and not bool((np.abs(lfp).reshape(n, calls, PER_CALL).max(axis=2) == 0).any())   # no call left unwritten
    off = float(np.max(np.abs(readings(pre, lfp) - b["beta_end"]) / b["beta_end"].mean(axis=1, keepdims=True))) if whole and len(pre) == n else float("inf")
    ok = set(a) == set(b) and all(same.values()) and whole and off < TOLERANCE and not meta["twin_dirty"] and not meta["code_changed_during_run"]
    return dict(ok=bool(ok), same=same, copies=n, calls=calls, readings_compared=int(a["beta_end"].size), lfp_complete=bool(whole),
                largest_gap_of_a_reading_from_the_lfp=off, wall_hours_with_pauses=meta["wall_s"] / 3600,
                gpu_hours_from_median=meta["call_s_median"] * (low.SETUP_CALLS + calls) / 3600, call_s_median=meta["call_s_median"], resumed_after_calls=meta["resumed_after_calls"],
                twin_commit=meta["twin_commit"])


# ---------------------------------------------------------------- other bands


def levels(pre, lfp, up, window):
    """{band: mean rectified band-passed LFP over the scored calls [whole, drive up, drive down]} of one copy."""
    from scipy.signal import butter, sosfiltfilt
    keep, out = np.zeros(len(lfp), bool), {}
    keep[window[0] * PER_CALL:window[1] * PER_CALL] = True
    for name, band in BANDS.items():
        sos = butter(4, band, btype="bandpass", fs=FS_HZ, output="sos")
        y = np.abs(sosfiltfilt(sos, np.concatenate([pre, lfp]).astype(float))[len(pre):])
        out[name] = [float(y[keep & m].mean()) for m in (np.ones_like(up), up, ~up)]
    return out


def word(on_minus_constant, on_minus_blind):
    """holds: on time is 3 points or more above both, intervals above 0. doesn't hold: for either, 3 is ruled out."""
    got = [low.reading(d) for d in (on_minus_constant, on_minus_blind)]
    return "holds" if set(got) == {"better"} else "doesn't hold" if any(x.startswith("can't") for x in got) else "unclear"


def score(first, out):
    """Suppression and differences in every band, in points: paired by seed, averaged over the two seeds of a burst
    signal, 95 % intervals over the ten signals."""
    with open(os.path.join(first, "table.json")) as fh:
        facts = json.load(fh)["patterns"]
    pre, lfp = np.load(os.path.join(out, "pre_lfp.npy")), np.load(os.path.join(out, "lfp.npy"), mmap_mode="r")
    ms = bw.SS_MS + pt.dbs.ONSET_AFTER_SS_MS + 1000.0 * np.arange(lfp.shape[1]) / FS_HZ
    level, seeds = {}, sorted(int(s) for s in facts)
    for i, x in enumerate(first_run(out)["labels"]):
        c, s = str(x).split("/")
        t, v = sig.burst_schedule(sig.burst_signal(int(s)), bw.HIGH_NA, ms[-1])
        up = v[np.searchsorted(t, ms + 1e-6, side="right") - 1] > bw.HIGH_NA - sig.SCALE_NA / 2
        level[c, int(s)] = levels(pre[i], np.asarray(lfp[i]), up, facts[s]["window"])

    def over(f):
        x = {s: f(s) for s in seeds}
        return pt.interval([np.mean([x[s] for s in seeds if facts[str(s)]["signal"] == g]) for g in sorted({f_["signal"] for f_ in facts.values()})])

    def supp(c, s, b, i):
        return 100.0 * (1.0 - level[c, s][b][i] / level["off", s][b][i])
    res = dict(suppression={c: {b: {p: over(lambda s: supp(c, s, b, i)) for i, p in enumerate(PARTS)} for b in BANDS} for c in low.CONDITIONS[1:]},
               contrasts={"%s-%s" % (x, y): {b: {p: over(lambda s: supp(x, s, b, i) - supp(y, s, b, i)) for i, p in enumerate(PARTS)} for b in BANDS}
                          for x, y in low.CONTRASTS},
               off_burst_over_gap={b: over(lambda s: level["off", s][b][1] / level["off", s][b][2]) for b in BANDS})
    return dict(res, word=word(*(res["contrasts"][c]["13-35"]["whole"] for c in ("on_time-constant", "on_time-blind"))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "verify", "score"))
    ap.add_argument("--first", required=True, help="the first run's folder: table.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint-every-s", type=float, default=900.0)
    a = ap.parse_args()
    if a.cmd == "verify":
        res = verify(a.first, a.out)
        pt.write(os.path.join(a.out, "same.json"), res)
        print(json.dumps(res, indent=1))
        if not res["ok"]:
            raise SystemExit("not the same run: don't score it")
        return
    if a.cmd == "score":
        with open(os.path.join(a.out, "same.json")) as fh:
            if not json.load(fh)["ok"]:
                raise SystemExit("the rerun isn't the first run: nothing is scored")
        res = score(a.first, a.out)
        pt.write(os.path.join(a.out, "band.json"), res)
        for c, v in res["contrasts"].items():
            for b, parts in v.items():
                print("%-17s %-5s Hz" % (c, b), "  ".join("%s %+.1f [%+.1f, %+.1f]" % (p, d["mean"], *d["ci95"]) for p, d in parts.items()))
        print("over 13-35 Hz:", res["word"])
        return
    if bw.code_state(pt.ROOT)["twin_dirty"]:
        raise SystemExit("the code has uncommitted changes")
    want, copies = first_run(a.first), low.final_copies(PICK)
    if not same_plan(copies, want):
        raise SystemExit("the plan isn't the first run's")
    from fleming_twin import batch
    batch.ClosedLoop = recording(batch.ClosedLoop, a.out, want)      # pt.run and the checkpoints look it up there
    pt.run(argparse.Namespace(out=a.out, duration_s=low.FULL * pt.PERIOD_S, dtype="f64+cableds",
                              checkpoint_every_s=a.checkpoint_every_s, min_free_gb=10.0, leave_after=0),
           copies, "timing_lfp", __file__)


if __name__ == "__main__":
    main()
