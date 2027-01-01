# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Varying beta on the twin: our own study, [page](varying-beta.md) (``adapters/scenarios/varying_beta.py``), many copies at once.

    twin/.venv/bin/python -I twin/studies/varying_beta.py run --root <checkout> --out DIR
        --copies step:off,dual_lif high:off [--seed-start 210] [--seeds 6] [--duration-s 60]
    twin/.venv/bin/python -I twin/studies/varying_beta.py check --root R --out DIR --saved BISWAS_RUNS
    twin/.venv/bin/python -I twin/studies/varying_beta.py score --root R --out DIR [DIR ...] --grid GRID_RUNS
        --neuron-verdict verdict.json --json F
    twin/.venv/bin/python -I twin/studies/varying_beta.py falls --root R --out DIR [DIR ...]    # how long the dual LIF's current takes to come down

The run mirrors ``biswas2024.py`` (current control clipped to 0..3 mA, a call every 20 ms) with one change: the
6 s steady state runs at the script's 0.245 nA, then the arm's own bias holds from there (through the 2.02 s
before the first call) and changes only at controller calls, as the NEURON plant changes it. ``check``: the
``high`` arm's copies must equal the saved Biswas copies of the same seed exactly. ``score`` refuses until
the NEURON check has agreed. Checkpoints as ``biswas2024.py``: the same command from the same commit resumes; SIGTERM or
SIGUSR1 saves and exits 75.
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

REC = ("x1_in", "amp", "beta_end")


def core(root, allow_code):
    sys.path.insert(0, st.paper_only_root(root, allow_code))
    from adapters.scenarios import varying_beta
    return varying_beta


def parse_copies(vb, specs):
    """["arm:label,label", ...] -> [(arm, label)], every one known and listed once."""
    out = []
    for spec in specs:
        arm, _, labels = spec.partition(":")
        out += [(arm, c) for c in labels.split(",")]
    bad = [x for x in out if x[0] not in vb.ARMS or x[1] not in vb.LABELS]
    if bad or len(set(out)) != len(out):
        raise SystemExit("unknown or repeated copies: %s" % (bad or specs))
    return out


def code_sha256(root):
    """The code a copy's numbers depend on: the twin, this runner and what it imports, the core's scenarios and controllers."""
    h = bw.hashlib.sha256()
    files = bw.glob.glob(os.path.join(TWIN_DIR, "fleming_twin", "*.py")) + [
        os.path.join(TWIN_DIR, "studies", f) for f in ("varying_beta.py", "biswas2024.py", "selftuning.py")] + [
        p for d in ("adapters", "controllers") for p in bw.glob.glob(os.path.join(root, d, "**", "*.py"), recursive=True)]
    for p in sorted(files):
        with open(p, "rb") as fh:
            h.update(os.path.basename(p).encode() + b"\0" + fh.read() + b"\0")
    return h.hexdigest()


def schedule(vb, arm, duration_s, call_ms):
    """(times_ms, nA) from the simulation's start: the script's bias through the steady state, then the arm's."""
    steps = vb.bias_steps(arm, duration_s)
    times = [0.0, bw.SS_MS] + [call_ms(k) for k, _ in steps[1:]]
    return times, [vb.SCRIPT_NA] + [b for _, b in steps]


def run(a):
    vb = core(a.root, a.allow_code_root)
    from adapters.interface import Observation
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from fleming_twin import batch, checkpoint as ckpt, network, precision
    from pawtrace import checkpoint as pck
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    out = os.path.join(a.out, "seeds%d-%d" % (seeds[0], seeds[-1]))
    n = int(round(a.duration_s / vb.PERIOD_S))
    pairs = parse_copies(vb, a.copies)
    settings = dict(dtype=a.dtype, duration_s=a.duration_s, copies=[list(p) for p in pairs], code_sha256=code_sha256(a.root))
    if os.path.exists(os.path.join(out, "table.json")):
        with open(os.path.join(out, "table.json")) as fh:
            done = json.load(fh)
        if any(done.get(k) != v for k, v in settings.items()):
            raise SystemExit("%s is done with other settings or code: use another --out" % out)
        print("done already: %s" % out)
        return
    if bw.low_disk(a):
        raise SystemExit("refusing to start: under %g GB free" % a.min_free_gb)
    copies = [(arm, c, s) for arm, c in pairs for s in seeds]
    B, prec = len(copies), precision.parse(a.dtype)
    ctrls = [vb.make_controller(c) for _, c, _ in copies]
    for c in ctrls:
        c.reset(0)
    key = bw.run_key(a, [(c, s, arm) for arm, c, s in copies], [], jax)
    with open(os.path.abspath(__file__), "rb") as fh:
        key["runner_sha256"] = bw.hashlib.sha256(fh.read()).hexdigest()
    store = pck.for_run(default_root=os.path.join(a.out, "checkpoints"), every_s=a.checkpoint_every_s, keep=2, fresh=a.fresh)
    lane = store.lane("varying_beta.%s" % os.path.basename(out), key=key)
    try:
        ck = lane.latest()
    except pck.KeyMismatch as e:
        raise SystemExit("%s: its checkpoints were made with other settings or code (%s); go back to that commit, or --fresh "
                         "to start over" % (out, e))
    code0 = bw.code_state(a.root)
    rec = {k: np.zeros((B, n)) for k in REC}
    t0, k0, wall0, resumed = time.time(), 0, 0.0, []

    def schedules(train):  # a call's bias starts at the step the call is made on
        return [schedule(vb, arm, a.duration_s, lambda k: train.call_step(k) * network.DT) for arm, _, _ in copies]

    if ck is None:
        ss = batch.Twin(batch.seed_keys([1000 + s for s in seeds]), prec)
        ss.advance_to(int(round(bw.SS_MS / network.DT)))
        print("steady states: %d, %.0f s; %d copies" % (ss.B, time.time() - t0, B), flush=True)
        tw = batch.copies(ss, [seeds.index(s) for _, _, s in copies],
                          jnp.stack([jax.random.fold_in(jax.random.PRNGKey(s), 10) for _, _, s in copies]))
        del ss
        loop = batch.ClosedLoop(tw, bw.SS_MS)
        tw.set_bias_schedule(schedules(loop.train))
        obs = loop.start()
    else:
        s_ = ck.read_json("runner.json")
        tw = ckpt.load_twin(ck.path, s_["twin"])
        loop = ckpt.load_loop(tw, ck.path, s_["loop"])
        tw.set_bias_schedule(schedules(loop.train))
        for c, state in zip(ctrls, s_["controllers"], strict=True):
            c.load_checkpoint(None, state)
        with np.load(ck.file("runner.npz")) as z:
            for name in REC:
                rec[name][:, :ck.step + 1] = z[name]
        obs = dict(beta=loop.history["beta"][-1])
        k0, wall0, resumed = ck.step + 1, s_["wall_s"], s_["resumed"] + [ck.step]
        lane.resumed(ck)
        print("resumed after call %d" % ck.step, flush=True)
    stop = ckpt.StopRequest().install()
    for k in range(k0, n):
        t = k * vb.PERIOD_S
        rec["x1_in"][:, k] = obs["beta"]
        for i, c in enumerate(ctrls):
            o = Observation(t_start_s=t - vb.PERIOD_S, t_end_s=t, values={"beta_arv": rec["x1_in"][i, k:k + 1]}, specs={})
            rec["amp"][i, k] = min(max(float(c.act(o).amplitude), 0.0), 3.0)
        obs = loop.step(rec["amp"][:, k])
        rec["beta_end"][:, k] = obs["beta"]
        if k % 250 == 0:
            print("t = %.0f s, %.0f s wall" % (t, time.time() - t0 + wall0), flush=True)
        low = k % 25 == 0 and bw.low_disk(a)
        if k < n - 1 and (stop.requested or low or lane.due(k)):
            with lane.save(k) as folder:
                s_ = dict(k=k, wall_s=time.time() - t0 + wall0, resumed=resumed, twin=ckpt.save_twin(tw, folder),
                          loop=ckpt.save_loop(loop, folder), controllers=[c.save_checkpoint(None) for c in ctrls])
                np.savez(os.path.join(folder, "runner.npz"), **{m: v[:, :k + 1] for m, v in rec.items()})
                with open(os.path.join(folder, "runner.json"), "w") as fh:
                    json.dump(s_, fh)
            if stop.requested or low:
                lane.close()
                print("stopped after call %d; the same command resumes" % k, flush=True)
                sys.exit(ckpt.EXIT_CHECKPOINTED)
    if not all(np.isfinite(v).all() for v in rec.values()):
        raise SystemExit("a copy has a NaN or infinite value; nothing saved")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "table.tmp.npz"), labels=np.array(["%s/%s/%d" % c for c in copies]), **rec)
    os.replace(os.path.join(out, "table.tmp.npz"), os.path.join(out, "table.npz"))
    meta = dict(kind="varying-beta-twin", note="our own experiment on our rebuilds, not a replication", seeds=seeds,
                **settings, **code0, code_changed_during_run=bw.code_state(a.root) != code0,
                wall_s=time.time() - t0 + wall0, copies_run=B, resumed_after_calls=resumed, jax=jax.__version__,
                backend=jax.default_backend(), device=jax.devices()[0].device_kind,
                bias_steps={arm: vb.bias_steps(arm, a.duration_s) for arm in sorted({p[0] for p in pairs}) if arm != "drift"},
                controllers={c: x.describe() for (_, c, _), x in zip(copies, ctrls)})
    with open(os.path.join(out, "table.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    lane.finish()
    print("wall %.0f s -> %s" % (meta["wall_s"], out))


def check(a):
    """Every ``high`` copy a saved Biswas run also has: the calls both hold must be exactly equal."""
    core(a.root, a.allow_code_root)
    ref, pairs = {}, 0
    for path in sorted(bw.glob.glob(os.path.join(a.saved, "seeds*", "table.npz"))):
        with np.load(path) as z:
            ref.update({str(x): b for x, b in zip(z["labels"], z["beta_end"]) if "@" not in str(x)})
    for path in sorted(bw.glob.glob(os.path.join(a.out, "seeds*", "table.npz"))):
        with np.load(path) as z:
            for x, b in zip(z["labels"], z["beta_end"]):
                arm, c, s = str(x).split("/")
                r = ref.get("%s/%s" % (c, s))
                if arm != "high" or r is None:
                    continue
                m = min(len(b), len(r))
                if not np.array_equal(b[:m], r[:m]):
                    raise SystemExit("%s differs from the saved copy, first at call %d" % (x, int(np.argmax(b[:m] != r[:m]))))
                pairs += 1
    if not pairs:
        raise SystemExit("nothing to compare in %s" % a.out)
    print("%d copies equal the saved Biswas runs exactly" % pairs)


def load(dirs):
    """{(arm, label, seed): (amp mA, beta uV)} over the chunks in ``dirs``; a copy in two chunks is refused."""
    out = {}
    for path in sorted(p for d in dirs for p in bw.glob.glob(os.path.join(d, "seeds*", "table.npz"))):
        with open(os.path.join(os.path.dirname(path), "table.json")) as fh:
            m = json.load(fh)
        if m["twin_dirty"] or m["root_dirty"] or m["code_changed_during_run"]:
            raise SystemExit("%s ran on uncommitted code" % path)
        with np.load(path) as z:
            amp, beta = z["amp"], z["beta_end"] * 1000.0
            for i, x in enumerate(z["labels"]):
                arm, c, s = str(x).split("/")
                if (arm, c, int(s)) in out:
                    raise SystemExit("%s is in two chunks" % x)
                out[arm, c, int(s)] = (amp[i], beta[i])
    return out


def load_grid(path_dir):
    """The saved drive x ramp map's fixed-level runs at our three levels, as (arm, label, seed)."""
    want = {"first-pass": "high", "D0.2250-T5": "low", "D0.2300-T5": "mid"}
    out = {}
    for path in sorted(bw.glob.glob(os.path.join(path_dir, "seeds*", "table.npz"))):
        with np.load(path) as z:
            amp, beta = z["amp"], z["beta_end"] * 1000.0
            for i, x in enumerate(z["labels"]):
                c, s, v = bw.parse_label(x)
                if v in want and c in ("off", "onoff_lif", "dual_lif"):
                    out[want[v], c, s] = (amp[i], beta[i])
    return out


def agreed(path):
    with open(path) as fh:
        return json.load(fh)["verdict"] == "agrees"


def score(a):
    vb = core(a.root, a.allow_code_root)
    if not agreed(a.neuron_verdict):
        raise SystemExit("the NEURON check didn't agree: nothing is scored")
    runs = load(a.out)
    res = vb.score(runs, load_grid(a.grid))
    with open(a.json, "w") as fh:
        json.dump(res, fh, indent=1)
    f = lambda x: "%7.1f +-%5.1f" % (x["mean"], x["sd"]) if x["mean"] is not None else "median %.1f" % x["median"]
    print("Our own experiment on our rebuilds, not a replication. Time above target and power (% of open loop), mean +- seed sd")
    print("%-22s %5s" % ("", "seeds") + "".join("%16s" % n for n in ("above RISE", "above HIGH", "above END", "power RISE", "power HIGH", "power END")))
    for name, c in res["cells"].items():
        print("%-22s %5d" % (name, len(c["seeds"])) + "".join("%16s" % f(c[k + w]) for k in ("above_", "power_") for w in ("rise", "high", "end")))
    for gate in ("A", "B"):
        for lab, g in res[gate].items():
            print("%s %-14s %+.1f [%+.1f, %+.1f] against %g: %s" % (gate, lab, g["mean"], g["lo"], g["hi"], g["limit"], g["verdict"]))
    for name, c in res["cells"].items():
        for k in ("recovery_s", "turn_down_s", "whole_above", "whole_power"):
            if k in c:
                print("%-22s %-22s %s  %s" % (name, k, f(c[k]), np.round(c[k]["values"], 2)))
    for lab, d in res["against_self_tuning"].items():
        for k, g in d.items():
            print("%-14s minus self-tuning, %-15s %+.2f [%+.2f, %+.2f] %s" % (lab, k, g["mean"], g["lo"], g["hi"], "different" if g["different"] else "no clear difference"))
    for lab, r in res["fixed_levels"].items():
        print("fixed levels %-14s (%s, %d seeds)" % (lab, r["from"], len(r["seeds"])), {q: {k: round(v["mean"], 1) for k, v in r[q].items()} for q in ("above", "power")},
              {g: r[g]["verdict"] for g in ("A", "B") if g in r})


def falls(a):
    vb = core(a.root, a.allow_code_root)
    for (arm, c, s), (amp, _) in sorted(load(a.out).items()):
        if arm == "step" and c in ("dual_lif", vb.SLOW):
            print("%-14s seed %d: first at 0.4 mA or less %.1f s after beta falls (%.0f s run)" % (c, s, vb.first_down_s(amp), len(amp) * vb.PERIOD_S))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r, c, q, f = (sub.add_parser(x) for x in ("run", "check", "score", "falls"))
    for p in (r, c, q, f):
        p.add_argument("--root", required=True)
        p.add_argument("--out", required=True, nargs="+" if p in (q, f) else None)
        p.add_argument("--allow-code-root", action="store_true")
    c.add_argument("--saved", required=True)
    for name in ("--grid", "--neuron-verdict", "--json"):
        q.add_argument(name, required=True)
    r.add_argument("--copies", nargs="+", required=True)
    r.add_argument("--seed-start", type=int, required=True)
    r.add_argument("--seeds", type=int, required=True)
    r.add_argument("--duration-s", type=float, default=60.0)
    r.add_argument("--dtype", default=st.DEFAULT_DTYPE, type=st.dtype_arg)
    r.add_argument("--checkpoint-every-s", type=float, default=1800.0)
    r.add_argument("--min-free-gb", type=float, default=10.0)
    r.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    {"run": run, "check": check, "score": score, "falls": falls}[a.cmd](a)


if __name__ == "__main__":
    main()
