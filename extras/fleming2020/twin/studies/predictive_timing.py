# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Does the timing of stimulation matter when beta comes in bursts? Fixed patterns on the twin, no controller.

    P=twin/.venv/bin/python; S=twin/studies/predictive_timing.py
    $P -I $S plan  --out DIR                          # the patterns and their power; no simulation
    $P -I $S run   --out DIR [--checkpoint-every-s 1800]
    $P -I $S score --out DIR
    $P -I $S smoke-check --out DIR                    # does a short test run hold together, and is the full one in time? shows no result

The cortical drive plays the linked model's shipped burst signals (``clinical_bursts.py``; seed s
gets signal s mod 10 + 1). Because each burst's time is known, a fixed pattern (0 or a peak amplitude, ramped
at 12 mA/s) can follow the drive exactly, 0.2 s late or 0.2 s early. Per seed, 11 copies: DBS off, and at
each peak (2.5 and 1.5 mA) ``on_time``, ``late``, ``early``, ``reordered`` (the same bursts in an order that
doesn't follow the drive) and ``constant`` (the power of ``on_time``).

* 0.2 s is 10 controller calls, so a shifted pattern holds the same amplitudes exactly 200 ms later or earlier.
  The script's 130 Hz pulse clock runs on by itself; 26 of its pulses take 199.94 ms, so each amplitude meets the
  same number of pulses but for a few calls (power within 0.2 %, tests/test_predictive_timing.py).
* Only bursts whose on-time, late and early pulses all fall inside the run are stimulated. All stimulation, the
  constant's too, and the scored readings sit in one window per seed, from 0.2 s before the first such burst to
  0.2 s after the last one's ramp. So all three timings hold the same pulses, and no scored burst is left out.
* Beta is the script's own reading after each call.

The run: a 6 s steady state at 0.245 nA, 2.02 s without DBS, then one call per
20 ms. SIGTERM or SIGUSR1 saves a checkpoint and exits 75; the same command from the same commit goes on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

TWIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(TWIN_DIR, "..", "..", ".."))
sys.path.insert(0, TWIN_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import biswas2024 as bw  # noqa: E402
import clinical_bursts as sig  # noqa: E402
from fleming_twin import dbs  # noqa: E402

PERIOD_S = dbs.PERIOD_MS / 1000.0
STEP_MA = 12.0 * PERIOD_S           # Fleming, Dunn & Lowery 2020: 3 mA in 250 ms
PEAKS_MA = (2.5, 1.5)               # the first one decides
SHIFT_CALLS = 10                    # 0.2 s
RAMP_CALLS = math.ceil(max(PEAKS_MA) / STEP_MA - 1e-9)
READ_LAG_CALLS = 6                  # the reading saved with call k covers calls k-9 to k-4, about
TIMINGS = ("on_time", "late", "early", "reordered", "constant")
LABELS = ("off",) + tuple("%s@%g" % (t, p) for p in PEAKS_MA for t in TIMINGS)
WINDOWS_S = ((0.0, 22.0), (22.0, 30.0))   # the model's striatal input ends 22 s after the first call
MARGIN = 3.0                        # points of beta suppression
REC = ("amp", "beta_end")
LIMIT_S = 9000.0                    # the full run's hard limit, 2.5 h of running


# ---------------------------------------------------------------- the patterns


def drive_high(signal, n):
    """Is the drive at its high level when call k (0 .. n-1) sets the amplitude?"""
    t, v = sig.burst_schedule(signal, bw.HIGH_NA, end_ms(n))
    at = bw.SS_MS + dbs.ONSET_AFTER_SS_MS + dbs.PERIOD_MS * np.arange(n)
    return v[np.searchsorted(t, at + 1e-6, side="right") - 1] > bw.HIGH_NA - sig.SCALE_NA / 2


def end_ms(n):
    return bw.SS_MS + dbs.ONSET_AFTER_SS_MS + dbs.PERIOD_MS * n


def runs(on):
    """[start, end) of each stretch of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(on, int), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def usable_bursts(high):
    """The drive's bursts that can be followed on time, late and early inside the run, ramps and readings included."""
    n = len(high)
    return [(a, b) for a, b in runs(high) if a >= SHIFT_CALLS and b + RAMP_CALLS + SHIFT_CALLS + READ_LAG_CALLS <= n]


def window(bursts):
    """[first, end) calls that hold every pulse of every pattern."""
    return bursts[0][0] - SHIFT_CALLS, bursts[-1][1] + RAMP_CALLS + SHIFT_CALLS


def ramped(bursts, peak, n):
    """Amplitude per call: towards ``peak`` inside a burst and towards 0 outside, at most STEP_MA a call."""
    on = np.zeros(n, bool)
    for a, b in bursts:
        on[a:b] = True
    amp, now = np.zeros(n), 0.0
    for k in range(n):
        now = min(now + STEP_MA, peak) if on[k] else max(now - STEP_MA, 0.0)
        amp[k] = now
    return amp


def shifted(amp, calls):
    """The pattern ``calls`` later (earlier if negative); refuses to lose any stimulation."""
    out = np.zeros_like(amp)
    if calls >= 0:
        out[calls:], lost = amp[:len(amp) - calls], amp[len(amp) - calls:]
    else:
        out[:calls], lost = amp[-calls:], amp[:-calls]
    if np.any(lost):
        raise ValueError("the shift pushes stimulation out of the run")
    return out


def reordered(bursts, high, seed, tries=500):
    """The same burst lengths and the same gaps with the bursts in another order: of ``tries`` seeded orders,
    the one that follows the drive least (largest |correlation| with it over shifts of up to 0.2 s, smallest)."""
    lengths = [b - a for a, b in bursts]
    gaps = [c - b for (_, b), (c, _) in zip(bursts, bursts[1:], strict=False)] + [0]
    n, rng, best = len(high), np.random.default_rng(seed), None
    span = slice(bursts[0][0], bursts[-1][1])
    drive = high[span] - high[span].mean()
    for _ in range(tries):
        at, new = bursts[0][0], []
        for i, gap in zip(rng.permutation(len(lengths)), gaps, strict=True):
            new.append((at, at + lengths[i]))
            at += lengths[i] + gap
        on = np.zeros(n)
        for a, b in new:
            on[a:b] = 1.0
        x = np.stack([np.roll(on, d)[span] for d in range(-SHIFT_CALLS, SHIFT_CALLS + 1)])
        x -= x.mean(axis=1, keepdims=True)
        worst = np.abs(x @ drive / np.sqrt((x ** 2).sum(axis=1) * (drive ** 2).sum())).max()
        if best is None or worst < best[0]:
            best = (worst, new)
    return best[1], float(best[0])


def pulse_weights(n):
    """How much of each call's pulses the plant plays: its unit samples on the 0.01 ms grid."""
    train = dbs.PulseTrain(bw.SS_MS)
    seg = [train.segment(k) for k in range(n)]
    return np.array([0.0 if s is None else float(np.sum(s[1])) for s in seg])


def power(amp, w):
    """Mean squared amplitude over the pulses delivered, mA^2."""
    return float(np.sum(w * np.asarray(amp) ** 2) / np.sum(w))


def patterns(seed, n):
    """({label: amplitude per call}, facts) for one seed."""
    high = drive_high(sig.burst_signal(seed), n)
    bursts, w = usable_bursts(high), pulse_weights(n)
    k0, k1 = window(bursts)
    order, follows = reordered(bursts, high, seed)
    out = {"off": np.zeros(n)}
    for p in PEAKS_MA:
        base = ramped(bursts, p, n)
        out["on_time@%g" % p] = base
        out["late@%g" % p] = shifted(base, SHIFT_CALLS)
        out["early@%g" % p] = shifted(base, -SHIFT_CALLS)
        out["reordered@%g" % p] = ramped(order, p, n)
        flat = np.zeros(n)
        flat[k0:k1] = math.sqrt(power(base[k0:k1], w[k0:k1]))
        out["constant@%g" % p] = flat
    facts = dict(signal=sig.burst_signal(seed), bursts=len(runs(high)), stimulated=len(bursts), window=[k0, k1],
                 drive_high_share=float(high.mean()), reordered_correlation=follows,
                 high_calls_left_out=int(high[k0:k1].sum() - sum(b - a for a, b in bursts)),
                 power_mA2={c: power(a[k0:k1], w[k0:k1]) for c, a in out.items()},
                 constant_mA={"%g" % p: float(out["constant@%g" % p].max()) for p in PEAKS_MA})
    return {c: out[c] for c in LABELS}, facts


# ---------------------------------------------------------------- scoring


def interval(x, level=0.95):
    from scipy.stats import t
    x = np.asarray(x, float)
    h = float(t.ppf((1 + level) / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return dict(n=len(x), mean=float(x.mean()), sd=float(x.std(ddof=1)), ci95=[float(x.mean()) - h, float(x.mean()) + h])


def verdict(on_minus_late, on_minus_constant):
    """The stop rule, from two ``interval`` dicts: (verdict, the reasons for a stop)."""
    late, const = on_minus_late, on_minus_constant
    if late["mean"] >= MARGIN and late["ci95"][0] > 0 and const["ci95"][0] > 0:
        return "go on", []
    why = ["can't be %g points better than late" % MARGIN] * (late["ci95"][1] < MARGIN)
    why += ["can't beat the constant"] * (const["ci95"][1] < 0)
    return ("stop" if why else "unclear"), why


def suppression(beta, off, keep=slice(None)):
    """% of the same seed's DBS-off mean beta removed."""
    return 100.0 * (1.0 - float(np.mean(beta[keep])) / float(np.mean(off[keep])))


def reading_masks(wins, n):
    """{part: seed -> which readings count}. ``wins``: {seed: (first, end) calls that are scored}."""
    # the reading saved with call k comes at call k+1 and covers 200 to 100 ms before it
    t_mid = (np.arange(n) + 1) * PERIOD_S - 0.15

    def inside(s):
        k = np.arange(n) - READ_LAG_CALLS
        return (k >= wins[s][0]) & (k < wins[s][1])

    def high_at(s):
        t, v = sig.burst_schedule(sig.burst_signal(s), bw.HIGH_NA, end_ms(n))
        ms = bw.SS_MS + dbs.ONSET_AFTER_SS_MS + 1000.0 * t_mid
        return v[np.searchsorted(t, ms + 1e-6, side="right") - 1] > bw.HIGH_NA - sig.SCALE_NA / 2
    parts = {"": inside, "@bursts": lambda s: inside(s) & high_at(s), "@gaps": lambda s: inside(s) & ~high_at(s)}
    parts.update({"@%g-%gs" % ab: (lambda s, ab=ab: inside(s) & (t_mid >= ab[0]) & (t_mid < ab[1])) for ab in WINDOWS_S})
    return parts


def score(got, seeds):
    """``got``: {(label, seed): {"amp", "beta_end"}} for every label and seed."""
    n = len(got["off", seeds[0]]["amp"])
    w = pulse_weights(n)
    wins = {s: window(usable_bursts(drive_high(sig.burst_signal(s), n))) for s in seeds}
    parts = reading_masks(wins, n)
    sup = {name: {c: np.array([suppression(got[c, s]["beta_end"], got["off", s]["beta_end"], keep(s)) for s in seeds])
                  for c in LABELS} for name, keep in parts.items()}
    res = dict(seeds=list(seeds), suppression={}, contrasts={}, power_pct={})
    for c in LABELS:
        res["power_pct"][c] = interval([
            100.0 * power(got[c, s]["amp"][slice(*wins[s])], w[slice(*wins[s])]) / 2.5 ** 2 for s in seeds]) if c != "off" else None
        res["suppression"][c] = {name or "whole": interval(v[c]) for name, v in sup.items()} if c != "off" else None
    for p in PEAKS_MA:
        for a, b in (("on_time", "late"), ("on_time", "constant"), ("early", "on_time"), ("early", "late"),
                     ("on_time", "reordered"), ("late", "constant"), ("reordered", "constant")):
            res["contrasts"]["%s-%s@%g" % (a, b, p)] = {
                name or "whole": interval(v["%s@%g" % (a, p)] - v["%s@%g" % (b, p)]) for name, v in sup.items()}
    main = "@%g" % PEAKS_MA[0]
    res["verdict"], res["stop_reasons"] = verdict(res["contrasts"]["on_time-late" + main]["whole"],
                                                  res["contrasts"]["on_time-constant" + main]["whole"])
    res["per_seed_suppression"] = {c: v.tolist() for c, v in sup[""].items()}
    return res


# ---------------------------------------------------------------- the run


def calls(a):
    return int(round(a.duration_s / PERIOD_S))


def copies_of(a):
    """[(label, seed)] and (copies, calls) amplitudes. Patterns are always built for the full 30 s."""
    seeds, full = list(range(a.seed_start, a.seed_start + a.seeds)), int(round(bw.DURATION_S / PERIOD_S))
    if calls(a) > full:
        raise SystemExit("the patterns are made for %g s" % bw.DURATION_S)
    pats = {s: patterns(s, full) for s in seeds}
    labels = [(c, s) for c in LABELS for s in seeds]
    return labels, np.stack([pats[s][0][c][:calls(a)] for c, s in labels]), {str(s): f for s, (_, f) in pats.items()}


def write(path, obj):
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + ".tmp", path)


def advance(loop, plan, rec, k0, stop, save, policy=None):
    """Play ``plan`` from call k0 on into ``rec``. ``stop(k)``: save and leave after call k. True once all is played.
    ``policy`` fills in the plan's NaN rows from what it has observed, and records its own series."""
    n = plan.shape[1]
    for k in range(k0, n):
        obs = loop.step(plan[:, k] if policy is None else policy.act(k, plan[:, k], rec))
        if policy is not None:
            policy.observe(obs["lfp"])
        rec["amp"][:, k], rec["beta_end"][:, k] = obs["amplitude"], obs["beta"]
        why = stop(k) if k < n - 1 else None
        if why:
            save(k)
        if why == "leave":
            return False
    return True


def shipped_drive(seed, end):
    """(times_ms, values_nA) of the seed's shipped burst signal."""
    return sig.burst_schedule(sig.burst_signal(seed), bw.HIGH_NA, end)


def run(a, copies=None, name="predictive_timing", runner=__file__, drive=shipped_drive, policy=None):
    """Play ``copies`` (as from ``copies_of``) and save them. ``name``, ``runner``: the study and its script.
    ``drive(seed, end_ms)``: the cortical drive. ``policy``: a controller for the plan's NaN rows (``onoff_low_power.Policy``)."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import batch, network, precision
    from fleming_twin import checkpoint as ckpt
    from pawtrace import checkpoint as pck
    labels, plan, facts = copies or copies_of(a)
    seeds, prec, (B, n) = sorted({s for _, s in labels}), precision.parse(a.dtype), plan.shape
    if os.path.exists(os.path.join(a.out, "table.json")):
        print("done already: %s" % a.out)
        return
    if bw.low_disk(a):
        raise SystemExit("refusing to start: under %g GB free" % a.min_free_gb)
    schedules = [drive(s, end_ms(n)) for _, s in labels]
    a.root = ROOT
    key = bw.run_key(a, [], [], jax)
    key["plan_sha256"] = hashlib.sha256(plan.tobytes()).hexdigest()
    code = b"".join(open(p, "rb").read() for p in sorted({os.path.abspath(__file__), os.path.abspath(sig.__file__), os.path.abspath(runner)}))
    key["runner_sha256"] = hashlib.sha256(code).hexdigest()
    key["drive_sha256"] = hashlib.sha256(b"".join(np.asarray(x, float).tobytes() for s in schedules for x in s)).hexdigest()
    key["policy"] = None if policy is None else policy.describe()
    store = pck.for_run(default_root=os.path.join(a.out, "checkpoints"), every_s=a.checkpoint_every_s, keep=2)
    lane = store.lane(name, key=key)
    ck, code0 = lane.latest(), bw.code_state(ROOT)
    rec = {m: np.zeros((B, n)) for m in REC + (() if policy is None else policy.RECORDS)}
    t0, k0, wall0, resumed, steps = time.time(), 0, 0.0, [], []
    if ck is None:
        ss = batch.Twin(batch.seed_keys([1000 + s for s in seeds]), prec)
        ss.advance_to(int(round(bw.SS_MS / network.DT)))
        print("steady states: %d, %.0f s; %d copies" % (ss.B, time.time() - t0, B), flush=True)
        tw = batch.copies(ss, [seeds.index(s) for _, s in labels],
                          jnp.stack([jax.random.fold_in(jax.random.PRNGKey(s), 10) for _, s in labels]))
        del ss
        tw.bias = jnp.asarray(np.full(B, bw.HIGH_NA), prec["input"])
        tw.set_bias_schedule(schedules)
        loop = batch.ClosedLoop(tw, bw.SS_MS)
        first = loop.start()
        if policy is not None:
            policy.observe(first["lfp"])
        print("first call after %.0f s" % (time.time() - t0), flush=True)
    else:
        s_ = ck.read_json("runner.json")
        tw = ckpt.load_twin(ck.path, s_["twin"])
        tw.set_bias_schedule(schedules)
        loop = ckpt.load_loop(tw, ck.path, s_["loop"])
        with np.load(ck.file("runner.npz")) as z:
            for m in rec:
                rec[m][:, :ck.step + 1] = z[m]
            if policy is not None:
                policy.restore({m[7:]: z[m] for m in z.files if m.startswith("policy_")})
        k0, wall0, resumed = ck.step + 1, s_["wall_s"], s_["resumed"] + [ck.step]
        steps = s_["steps_s"]
        lane.resumed(ck)
        print("resumed after call %d" % ck.step, flush=True)
    asked, clock = ckpt.StopRequest().install(), [time.time()]

    def stop(k):
        clock.append(time.time())
        if k % 25 == 0:
            print("t = %.1f s, %.0f s wall" % (k * PERIOD_S, time.time() - t0 + wall0), flush=True)
        if asked.requested or k + 1 == a.leave_after or (k % 25 == 0 and bw.low_disk(a)):
            return "leave"
        return "save" if lane.due(k) else None

    def save(k):
        with lane.save(k) as folder:
            s_ = dict(k=k, steps_s=steps + np.diff(clock).tolist(), wall_s=time.time() - t0 + wall0, resumed=resumed, twin=ckpt.save_twin(tw, folder),
                      loop=ckpt.save_loop(loop, folder))
            np.savez(os.path.join(folder, "runner.npz"), **{m: v[:, :k + 1] for m, v in rec.items()},
                     **({} if policy is None else {"policy_" + m: v for m, v in policy.state().items()}))
            with open(os.path.join(folder, "runner.json"), "w") as fh:
                json.dump(s_, fh)

    if not advance(loop, plan, rec, k0, stop, save, policy):
        lane.close()
        print("stopped; the same command goes on", flush=True)
        sys.exit(ckpt.EXIT_CHECKPOINTED)
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "table.tmp.npz")
    np.savez_compressed(tmp, labels=np.array(["%s/%d" % c for c in labels]), planned=plan, **rec,
                        **({} if policy is None else policy.extras()))
    os.replace(tmp, os.path.join(a.out, "table.npz"))
    write(os.path.join(a.out, "table.json"), dict(
        kind=name.replace("_", "-"), seeds=seeds, duration_s=a.duration_s, dtype=a.dtype, **code0,
        code_changed_during_run=bw.code_state(ROOT) != code0, wall_s=time.time() - t0 + wall0, copies=B,
        call_s_median=float(np.median(steps + np.diff(clock).tolist())), resumed_after_calls=resumed,
        jax=jax.__version__, device=jax.devices()[0].device_kind, patterns=facts))
    lane.finish()
    print("wall %.0f s -> %s" % (time.time() - t0 + wall0, a.out))


def load(a, copies=None):
    """{(label, seed): record} of a finished run, after checking that it played exactly its plan."""
    labels, plan, _ = copies or copies_of(a)
    with open(os.path.join(a.out, "table.json")) as fh:
        meta = json.load(fh)
    with np.load(os.path.join(a.out, "table.npz")) as z:
        names, arr = [str(x) for x in z["labels"]], {m: z[m] for m in REC}
    if meta["twin_dirty"] or meta["code_changed_during_run"]:
        raise SystemExit("the run's code wasn't one clean commit")
    if names != ["%s/%d" % c for c in labels] or not np.array_equal(arr["amp"], plan):
        raise SystemExit("the run didn't deliver the planned patterns")
    if not all(np.isfinite(v).all() for v in arr.values()):
        raise SystemExit("the run holds values that aren't numbers")
    return {c: {m: v[i] for m, v in arr.items()} for i, c in enumerate(labels)}, meta


def smoke_check(a):
    """Whether a short run holds together, and how long the full one would take. Shows no beta value."""
    got, meta = load(a)
    seeds, n = meta["seeds"], calls(a)
    same = differ = answered = 0
    for s in seeds:
        off = got["off", s]
        for c in LABELS[1:]:
            on = np.flatnonzero(got[c, s]["amp"])
            first = int(on[0]) if len(on) else n     # before its first pulse a copy is its seed's DBS-off run
            if not np.array_equal(got[c, s]["beta_end"][:first], off["beta_end"][:first]):
                raise SystemExit("%s/%d differs from DBS off before its first pulse" % (c, s))
            same, differ = same + first, differ + (n - first)
            answered += not np.array_equal(got[c, s]["beta_end"], off["beta_end"])
    full = meta["wall_s"] + (bw.DURATION_S / PERIOD_S - n) * meta["call_s_median"]
    res = dict(copies=len(got), calls=n, stimulated_calls=differ, equal_to_off_before_first_pulse=same,
               copies_the_circuit_answered=answered, resumed_after_calls=meta["resumed_after_calls"], call_s_median=meta["call_s_median"], wall_s=meta["wall_s"],
               full_run_s=full, twin_commit=meta["twin_commit"],
               ok=bool(full <= LIMIT_S and answered and meta["resumed_after_calls"]))
    write(os.path.join(a.out, "smoke.json"), res)
    print(json.dumps(res, indent=1))
    if not res["ok"]:
        raise SystemExit("not ok: over the time limit, no answer to the pulses, or never resumed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "run", "score", "smoke-check"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-start", type=int, default=440)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--duration-s", type=float, default=bw.DURATION_S)
    ap.add_argument("--dtype", default="f64+cableds")
    ap.add_argument("--checkpoint-every-s", type=float, default=1800.0)
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    ap.add_argument("--leave-after", type=int, default=0, help="save and exit 75 after this many calls (test runs)")
    ap.add_argument("--needs-smoke", help="run: start only if this smoke.json passed at the same commit")
    a = ap.parse_args()
    if a.cmd == "run":
        if a.needs_smoke:
            with open(a.needs_smoke) as fh:
                smoke = json.load(fh)
            now = bw.code_state(ROOT)
            if not smoke["ok"] or smoke["twin_commit"] != now["twin_commit"] or now["twin_dirty"]:
                raise SystemExit("the test run didn't pass at this commit, or the code has uncommitted changes")
        run(a)
        return
    if a.cmd == "smoke-check":
        smoke_check(a)
        return
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "plan":
        facts = copies_of(a)[2]
        write(os.path.join(a.out, "plan.json"), facts)
        for s, f in facts.items():
            p = f["power_mA2"]
            print("seed %s signal %2d: %d of %d bursts stimulated, calls %d-%d, %d high calls left out; %s; reordered |r| <= %.2f" % (
                s, f["signal"], f["stimulated"], f["bursts"], *f["window"], f["high_calls_left_out"], "; ".join(
                    "%g mA: constant %.4f mA, power %s" % (q, f["constant_mA"]["%g" % q], " ".join(
                        "%.5f" % p["%s@%g" % (t, q)] for t in TIMINGS)) for q in PEAKS_MA), f["reordered_correlation"]))
        return
    got, meta = load(a)
    res = score(got, meta["seeds"])
    write(os.path.join(a.out, "score.json"), res)
    for c, v in res["suppression"].items():
        if v:
            print("%-14s suppression %5.1f [%.1f, %.1f]  power %5.1f %%" % (
                c, v["whole"]["mean"], *v["whole"]["ci95"], res["power_pct"][c]["mean"]))
    for c, v in res["contrasts"].items():
        print("%-26s %+5.1f [%+.1f, %+.1f]" % (c, v["whole"]["mean"], *v["whole"]["ci95"]))
    print("verdict: %s %s" % (res["verdict"], "; ".join(res["stop_reasons"])))


if __name__ == "__main__":
    main()
