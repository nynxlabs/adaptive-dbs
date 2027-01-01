# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Siddique et al. 2026's comparison (arXiv 2607.05453, Table IV) on the twin, many copies at once.

    twin/.venv/bin/python -I twin/studies/siddique2026.py run --root <checkout> --out DIR
        [--seed-start 0] [--seeds 4] [--labels ...] [--arms constant bursts] [--dtype f64+cableds]
    twin/.venv/bin/python -I twin/studies/siddique2026.py summary --root R --out DIR
    twin/.venv/bin/python -I twin/studies/siddique2026.py check --root R --out DIR --biswas DIR

The controllers, drive and scores are the core's (``adapters.scenarios.siddique2026``, from the paper
only). The run mirrors ``biswas2024.py``: a 6 s steady state at 0.245 nA, 2.02 s DBS off at 0.245 nA,
then one call per 20 ms for 30 s, current control clipped to 0..3 mA. The ``bursts`` arm plays
the linked model's shipped burst signals (``burst_schedule``; seed s gets signal s mod 10 + 1). Checkpoints as ``biswas2024.py``: the same command from the same commit resumes; SIGTERM or
SIGUSR1 saves and exits 75. ``check``: every constant-drive off and open-loop copy must equal the saved
Biswas copy of its seed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

TWIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TWIN_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import biswas2024 as bw  # noqa: E402
import selftuning as st  # noqa: E402

ARMS = ("constant", "bursts")
# The linked Fleming model's shipped modulation files: burst_times_<k>.txt in ms, burst_level_<k>.txt x 0.02 nA
# added to the bias.
N_BURST_SIGNALS, BURST_SCALE_NA = 10, 0.02
REC = ("x1_in", "amp", "beta_end")


def core(root, allow_code):
    sys.path.insert(0, st.paper_only_root(root, allow_code))
    from adapters.scenarios import siddique2026
    return siddique2026


def burst_signal(seed):
    return seed % N_BURST_SIGNALS + 1


def burst_schedule(k, base_nA, end_ms):
    """(times_ms, values_nA) of shipped signal ``k`` on ``base_nA``: the base until its first time."""
    from fleming_twin import network
    t, lev = (np.loadtxt(os.path.join(network.UPSTREAM, "burst_%s_%d.txt" % (what, k)), delimiter=",")
              for what in ("times", "level"))
    if t.shape != lev.shape or np.any(np.diff(t) <= 0) or not set(np.unique(lev)) <= {-1.0, 0.0} or t[-1] < end_ms:
        raise SystemExit("burst signal %d isn't what this runner expects (or ends before %g ms)" % (k, end_ms))
    return np.concatenate([[0.0], t]), base_nA + BURST_SCALE_NA * np.concatenate([[0.0], lev])


def run(a):
    sq = core(a.root, a.allow_code_root)
    from adapters.interface import Observation
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import batch, checkpoint as ckpt, network, precision
    from pawtrace import checkpoint as pck
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    out = os.path.join(a.out, "seeds%d-%d" % (seeds[0], seeds[-1]))
    n = int(round(a.duration_s / sq.PERIOD_S))
    settings = dict(dtype=a.dtype, duration_s=a.duration_s, labels=list(a.labels or sq.LABELS), arms=list(a.arms))
    if os.path.exists(os.path.join(out, "table.json")):
        with open(os.path.join(out, "table.json")) as fh:
            done = json.load(fh)
        if any(done[k] != v for k, v in settings.items()):
            raise SystemExit("%s is done with other settings: use another --out" % out)
        print("done already: %s" % out)
        return
    if bw.low_disk(a):
        raise SystemExit("refusing to start: under %g GB free" % a.min_free_gb)
    copies = [(c, s, arm) for arm in settings["arms"] for c in settings["labels"] for s in seeds]
    B, prec = len(copies), precision.parse(a.dtype)
    if set(settings["arms"]) - set(ARMS):
        raise SystemExit("arms are %s" % (ARMS,))
    end_ms = bw.SS_MS + 2020.0 + 1000.0 * a.duration_s
    schedules = None
    if "bursts" in settings["arms"]:  # (then every copy is scheduled: one compiled program)
        schedules = [burst_schedule(burst_signal(s), bw.HIGH_NA, end_ms) if arm == "bursts" else ([0.0], [bw.HIGH_NA])
                     for _, s, arm in copies]
    ctrls = [sq.make_controller(c) for c, _, _ in copies]
    for c in ctrls:
        c.reset(0)
    key = bw.run_key(a, copies, [], jax)
    with open(os.path.abspath(__file__), "rb") as fh:
        key["runner_sha256"] = bw.hashlib.sha256(fh.read()).hexdigest()
    store = pck.for_run(default_root=os.path.join(a.out, "checkpoints"), every_s=a.checkpoint_every_s, keep=2, fresh=a.fresh)
    lane = store.lane("siddique.%s" % os.path.basename(out), key=key)
    try:
        ck = lane.latest()
    except pck.KeyMismatch as e:
        raise SystemExit("%s: its checkpoints were made with other settings or code (%s); go back to that commit, or --fresh "
                         "to start over" % (out, e))
    code0 = bw.code_state(a.root)
    rec = {k: np.zeros((B, n)) for k in REC}
    t0, k0, wall0, resumed = time.time(), 0, 0.0, []
    if ck is None:
        ss = batch.Twin(batch.seed_keys([1000 + s for s in seeds]), prec)
        ss.advance_to(int(round(bw.SS_MS / network.DT)))
        print("steady states: %d, %.0f s; %d copies" % (ss.B, time.time() - t0, B), flush=True)
        tw = batch.copies(ss, [seeds.index(s) for _, s, _ in copies],
                          jnp.stack([jax.random.fold_in(jax.random.PRNGKey(s), 10) for _, s, _ in copies]))
        del ss
        tw.bias = jnp.asarray(np.full(B, bw.HIGH_NA), prec["input"])
        tw.set_bias_schedule(schedules)
        loop = batch.ClosedLoop(tw, bw.SS_MS)
        obs = loop.start()
    else:
        s_ = ck.read_json("runner.json")
        tw = ckpt.load_twin(ck.path, s_["twin"])
        tw.set_bias_schedule(schedules)
        loop = ckpt.load_loop(tw, ck.path, s_["loop"])
        for c, state in zip(ctrls, s_["controllers"], strict=True):
            sq.set_controller_state(c, state)
        with np.load(ck.file("runner.npz")) as z:
            for name in REC:
                rec[name][:, :ck.step + 1] = z[name]
        obs = dict(beta=loop.history["beta"][-1])
        k0, wall0, resumed = ck.step + 1, s_["wall_s"], s_["resumed"] + [ck.step]
        lane.resumed(ck)
        print("resumed after call %d" % ck.step, flush=True)
    stop = ckpt.StopRequest().install()
    for k in range(k0, n):
        t = k * sq.PERIOD_S
        rec["x1_in"][:, k] = obs["beta"]
        for i, c in enumerate(ctrls):
            o = Observation(t_start_s=t - sq.PERIOD_S, t_end_s=t, values={"beta_arv": rec["x1_in"][i, k:k + 1]}, specs={})
            rec["amp"][i, k] = min(max(float(c.act(o).amplitude), 0.0), 3.0)
        obs = loop.step(rec["amp"][:, k])
        rec["beta_end"][:, k] = obs["beta"]
        if k % 250 == 0:
            print("t = %.0f s, %.0f s wall" % (t, time.time() - t0 + wall0), flush=True)
        low = k % 25 == 0 and bw.low_disk(a)
        if k < n - 1 and (stop.requested or low or lane.due(k)):
            with lane.save(k) as folder:
                s_ = dict(k=k, wall_s=time.time() - t0 + wall0, resumed=resumed, twin=ckpt.save_twin(tw, folder),
                          loop=ckpt.save_loop(loop, folder), controllers=[sq.controller_state(c) for c in ctrls])
                np.savez(os.path.join(folder, "runner.npz"), **{m: v[:, :k + 1] for m, v in rec.items()})
                with open(os.path.join(folder, "runner.json"), "w") as fh:
                    json.dump(s_, fh)
            if stop.requested or low:
                lane.close()
                print("stopped after call %d; the same command resumes" % k, flush=True)
                sys.exit(ckpt.EXIT_CHECKPOINTED)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "table.tmp.npz"), labels=np.array(["%s/%d/%s" % c for c in copies]), **rec)
    os.replace(os.path.join(out, "table.tmp.npz"), os.path.join(out, "table.npz"))
    meta = dict(kind="siddique2026-twin", seeds=seeds, **settings, **code0, code_changed_during_run=bw.code_state(a.root) != code0,
                wall_s=time.time() - t0 + wall0, copies=B, resumed_after_calls=resumed, jax=jax.__version__,
                burst_signals={str(s): burst_signal(s) for s in seeds} if schedules else None, backend=jax.default_backend(), device=jax.devices()[0].device_kind,
                controllers={c: (x.describe() if hasattr(x, "describe") else {"class": type(x).__name__, "lower": x.lower,
                             "upper": x.upper, "ramp_mA_per_s": x.ramp_up}) for (c, _, _), x in zip(copies, ctrls)})
    with open(os.path.join(out, "table.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    lane.finish()
    print("wall %.0f s -> %s" % (meta["wall_s"], out))


def summary(a):
    sq = core(a.root, a.allow_code_root)
    got = sq.load(a.out)
    cols = ("power_pct", "se_printed", "se_suppression", "beta_mean_uV", "beta_above_pct", "amp_mean_mA", "amp_max_mA")
    for arm in ARMS:
        seeds = sorted(s for x, s in got if x == arm)
        if seeds:
            print("%s, seeds %s (mean +- seed sd)\n%-22s" % (arm, seeds, "") + "".join("%20s" % c for c in cols))
        for lab in (got[arm, seeds[0]] if seeds else ()):
            v = np.array([[got[arm, s][lab][c] for c in cols] for s in seeds])
            sd = v.std(0, ddof=1) if len(seeds) > 1 else np.full(len(cols), np.nan)
            print("%-22s" % lab + "".join("%12.3f +-%6.3f" % x for x in zip(v.mean(0), sd)))


def check(a):
    """Every constant-drive off and open-loop copy against the saved Biswas run of its seed: exactly equal."""
    ref, pairs = {}, 0
    for path in sorted(bw.glob.glob(os.path.join(a.biswas, "seeds*", "table.npz"))):
        with np.load(path) as z:
            ref.update({str(x): b for x, b in zip(z["labels"], z["beta_end"])})
    for path in sorted(bw.glob.glob(os.path.join(a.out, "seeds*", "table.npz"))):
        with np.load(path) as z:
            for x, b in zip(z["labels"], z["beta_end"]):
                c, s, arm = str(x).split("/")
                if arm != "constant" or c not in ("off", "open_loop"):
                    continue
                r = ref.get("%s/%s" % (c, s))
                if r is None:
                    raise SystemExit("no saved Biswas copy for %s seed %s" % (c, s))
                if not np.isfinite(b).all() or not np.array_equal(b, r[:len(b)]):
                    raise SystemExit("%s differs from the saved copy, first at call %d" % (x, int(np.argmax(b != r[:len(b)]))))
                pairs += 1
    if not pairs:
        raise SystemExit("nothing to compare in %s" % a.out)
    print("%d copies equal the saved Biswas runs exactly" % pairs)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r, s, c = sub.add_parser("run"), sub.add_parser("summary"), sub.add_parser("check")
    for p in (r, s, c):
        p.add_argument("--root", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--allow-code-root", action="store_true")
    c.add_argument("--biswas", required=True)
    r.add_argument("--labels", nargs="*")
    r.add_argument("--arms", nargs="*", default=list(ARMS))
    r.add_argument("--seed-start", type=int, default=0)
    r.add_argument("--seeds", type=int, default=4)
    r.add_argument("--dtype", default=st.DEFAULT_DTYPE, type=st.dtype_arg)
    r.add_argument("--duration-s", type=float, default=bw.DURATION_S)
    r.add_argument("--checkpoint-every-s", type=float, default=1800.0)
    r.add_argument("--min-free-gb", type=float, default=10.0)
    r.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    {"run": run, "summary": summary, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
