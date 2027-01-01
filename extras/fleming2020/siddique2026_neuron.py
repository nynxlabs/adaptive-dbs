# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""NEURON checks of the GPU twin for Siddique et al. 2026's comparison (arXiv 2607.05453), on the original
Fleming 2020 circuit, 30 s runs. Every rule was fixed before the runs it judges.

    M="uv run python -m extras.fleming2020.siddique2026_neuron"
    $M run --label onoff --arm constant --seed S [--out DIR] [--ss-root DIR]     # one run (resumes)
    $M reuse --label off --seed S --saved DIR                                    # can a saved run stand in?
    $M prove --what NAME                                                         # before set 2: PROOFS
    $M judge --set 1 --twin DIR [DIR ...] --saved DIR [--out DIR]

Sets: 0 = SiLIF at constant drive, against four twin seeds; 1 = Fleming's on-off and dual at constant drive; 2 = all
five rows with burst drive, which we judged in two parts at set 2's limits (2-baselines, then 2-silif). ``judge``
compares the mean of NEURON seeds 0 and 1 with the twin's mean, per number: the largest gap allowed is t x twin seed
sd x sqrt(1/2 + 1/n_twin), t two-sided at the set's error rate shared equally over its items, or 5 % of the twin mean
if that's larger. Seeds aren't paired: the same seed number gives unrelated draws on the two simulators. ``reuse``
reruns the first second of a saved Biswas & An run (off, open_loop) and requires every logged series to match;
``judge`` compares the two again before it uses a saved run.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from adapters.interface import Observation
from adapters.scenarios import biswas2024 as bz
from adapters.scenarios import siddique2026 as sq
from adapters.scenarios.fleming2020_selftuning import COLUMNS, load_result, run_scenario
from extras.fleming2020.plant import HERE, ROOT

OUT = ROOT / "runs" / "siddique2026" / "neuron"
SEEDS, N_CALLS = (0, 1), 1500
END_MS, DT_MS = 6000.0 + 2020.0 + 30000.0, 0.01   # the model's time at the last call; its step
ARM_TAG = {"constant": "high", "bursts": "bursts"}
CONTROLLER_ITEMS = (("power_pct",), ("se_printed",), ("beta_above_pct",), ("beta_left_pct",), ("amp_zero_pct", "amp_jump_mA"))
ITEMS = {"off": (("beta_mean_uV",),), "open_loop": (("beta_left_pct",),),   # (its efficiency is beta left / 24.4 uW)
         "onoff": CONTROLLER_ITEMS, "dual": CONTROLLER_ITEMS, "silif": CONTROLLER_ITEMS}
REPORTED = ("se_suppression", "beta_mean_uV", "amp_mean_mA", "amp_max_mA")
# set: (arm, rows, error rate over the whole set, twin seeds)
SETS = {"0": ("constant", ("silif",), 0.05, range(4)),
        "1": ("constant", ("onoff", "dual"), 0.05, range(16)),
        "2": ("bursts", ("off", "open_loop", "onoff", "dual", "silif"), 0.05, range(16))}
PAPER = {("open_loop", "se_printed"): 1.80, ("onoff", "power_pct"): 41.0, ("onoff", "se_printed"): 8.10,
         ("dual", "power_pct"): 52.0, ("dual", "se_printed"): 5.70}
NEAR = 0.20
FLOOR = 0.05   # a gap under 5 % of the twin mean is too small to matter here


# ---------------------------------------------------------------- runs


def run_id(label: str, arm: str, seed: int) -> str:
    return f"siddique30s-{ARM_TAG[arm]}-{label}-s{seed}"


def _run(label: str, arm: str, seed: int, duration_s: float, rid: str, out: Path, ss_root: str | None, checkpoints=None,
         schedule=None, progress=None):
    from extras.fleming2020.plant import FlemingPlant
    seen = []

    def factory(drive):
        sched = burst_schedule(seed) if schedule is None and arm == "bursts" else schedule
        extra = {} if sched is None else {"bias_schedule": sched}
        # hang_timeout_s is wall time: the job queue may freeze the model for hours, so the backstop is a day
        seen.append(FlemingPlant(seed, drive, max_duration_s=30.0, ss_root=ss_root, out=out / "model" / rid,
                                 hang_timeout_s=86400.0, **extra))
        return seen[-1]

    r = run_scenario(factory, sq.make_controller(label), bz.scenario(30.0, "high"), seed=seed, duration_s=duration_s,
                     out_dir=out, run_id=rid, impedance_mode="current", z0_kohm=sq.Z_E_KOHM, signal_map={},
                     to_uV=sq.TO_UV, meta={"paper": "siddique2026", "label": label, "arm": arm}, checkpoints=checkpoints,
                     restart_stale=True, progress=progress)
    ran = [p for p in seen if p.history]
    history = out / f"{rid}.history.json"      # what the plant saw and played, call by call
    if ran:
        history.write_text(json.dumps(ran[-1].history))
    elif not history.exists():
        raise SystemExit(f"{rid} is finished but its plant history was lost (killed between the two writes): move {rid}.json away and rerun")
    return r


def run(label: str, arm: str, seed: int, out: Path, ss_root: str | None) -> None:
    if arm == "bursts":
        set2_may_run(out)
    from pawtrace.checkpoint import for_run
    rid = run_id(label, arm, seed)
    store = for_run(default_root=str(out / "checkpoints"), every_s=1800.0, keep=2)
    print("complete:", _run(label, arm, seed, 30.0, rid, out, ss_root, store).complete)


def burst_schedule(seed: int) -> tuple:
    """The linked model's shipped burst signal for this seed (s mod 10 + 1), as the twin plays it
    (``twin/studies/siddique2026.py`` burst_schedule; a test holds the two equal): (t_ms, nA) from t = 0."""
    k = seed % 10 + 1
    t, level = (np.loadtxt(HERE / ".upstream" / f"burst_{what}_{k}.txt", delimiter=",") for what in ("times", "level"))
    if t.shape != level.shape or not set(np.unique(level)) <= {-1.0, 0.0} or t[-1] < END_MS:
        raise SystemExit(f"burst signal {k} isn't what this runner expects")
    return tuple(zip([0.0, *t.tolist()], (0.245 + 0.02 * np.concatenate([[0.0], level])).tolist()))


PROOFS = ("flat-off", "flat-silif", "plain-silif", "resume")


def prove(what: str, seed: int, out: Path, saved: str, ss_root: str | None) -> None:
    """What set 2 rests on, on the real network. ``flat-*``: 1 s with a stop at
    every switch time of the burst signal but the bias never changed equals the saved constant-drive run.
    ``plain-silif``: so does a run without a schedule on today's plant code. ``resume``: on-off under bursts, stopped
    between two switches and resumed from a checkpoint made while the bias was low, equals the straight run."""
    out = out / "proofs"
    if what != "resume":
        kind, label = what.split("-")
        old = load_result(saved_path(saved, "off", seed) if label == "off" else out.parent / f"{run_id('silif', 'constant', seed)}.json")
        flat = tuple((t, 0.245) for t, _ in burst_schedule(seed)) if kind == "flat" else None
        diff = same_start(_run(label, "constant", seed, 1.0, f"{what}-s{seed}", out, ss_root, schedule=flat), old)
        if diff:
            raise SystemExit(f"{what} seed {seed}: differs from the saved run in {diff}")
        n = sum(len(h.get("bias_switches", [])) for h in json.loads((out / f"{what}-s{seed}.history.json").read_text()))
        if (n == 0) != (kind == "plain"):
            raise SystemExit(f"{what} seed {seed}: {n} stops made")
        print(f"{what} seed {seed}: first 50 calls equal the saved run in all {len(COLUMNS)} series, {n} stops made")
        return
    from pawtrace.checkpoint import for_run

    class Stop(Exception):
        pass

    def stop_after(k, n, row):
        if k == 20:
            raise Stop

    def store():
        return for_run(default_root=str(out / "checkpoints"), every_s=None, every_steps=15, keep=2)
    rid = f"resume-stopped-s{seed}"
    try:
        _run("onoff", "bursts", seed, 1.4, rid, out, ss_root, store(), progress=stop_after)
    except Stop:
        pass
    b = _run("onoff", "bursts", seed, 1.4, rid, out, ss_root, store())
    a = _run("onoff", "bursts", seed, 1.4, f"resume-straight-s{seed}", out, ss_root)
    ha, hb = (json.loads((out / f"{x.run_id}.history.json").read_text()) for x in (a, b))
    at = [x["step"] for x in b.meta["checkpoints"]["resumed_from"]]
    if not at or ha[at[0] + 1]["bias_nA"] >= 0.245:
        raise SystemExit(f"resume seed {seed}: not a test (resumed from {at}, or not while the bias was low)")
    if a.steps != b.steps or ha != hb:
        raise SystemExit(f"resume seed {seed}: the resumed run differs from the straight one")
    print(f"resume seed {seed}: stopped at call 20, resumed from call {at[0]}; all series and the plant's own log are identical, "
          f"{sum(len(h['bias_switches']) for h in ha)} switches")


def same_start(new, old) -> list[str]:
    n = len(new.steps["t_s"])
    return [c for c in COLUMNS if new.steps[c] != old.steps[c][:n]] + (["calls"] if n != 50 or not old.complete else [])


def saved_path(saved: str, label: str, seed: int) -> Path:
    return Path(saved) / f"biswas30s-high-{label}-s{seed}.json"


def reuse(label: str, seed: int, saved: str, out: Path, ss_root: str | None) -> None:
    diff = same_start(_run(label, "constant", seed, 1.0, f"reuse1s-high-{label}-s{seed}", out, ss_root), load_result(saved_path(saved, label, seed)))
    if diff:
        raise SystemExit(f"{label} seed {seed}: the saved run can't be reused; differs in {diff}. Redo it with `run --label {label}`")
    print(f"{label} seed {seed}: first 50 calls equal the saved run in all {len(COLUMNS)} series")


# ---------------------------------------------------------------- numbers


def neuron_run(label: str, arm: str, seed: int, out: Path, saved: str):
    """A finished 30 s run: this module's own, else (off and open loop, constant drive) a saved one whose first
    second was reproduced."""
    path = out / f"{run_id(label, arm, seed)}.json"
    if path.exists():
        r = load_result(path)
        if not replays_exactly(r, label, out / f"{path.stem}.history.json"):
            raise SystemExit(f"{path.stem}: the logged commands don't follow from the logged beta")
        if arm == "bursts":
            check_bursts_played(out / f"{path.stem}.history.json", seed)
    elif arm == "constant" and label in ("off", "open_loop"):
        r = load_result(saved_path(saved, label, seed))
        diff = same_start(load_result(out / f"reuse1s-high-{label}-s{seed}.json"), r)
        if diff:
            raise SystemExit(f"{label} seed {seed}: the saved run wasn't reproduced ({diff})")
    else:
        raise SystemExit(f"{path} is missing")
    if not r.complete or len(r.steps["t_s"]) != N_CALLS:
        raise SystemExit(f"{path.stem} isn't a finished 30 s run")
    return r


def check_bursts_played(history: Path, seed: int) -> None:
    """The model's own log holds every switch of the signal once, at its step and level, from the steady state to
    the last call."""
    made = [s for h in json.loads(history.read_text()) for s in h["bias_switches"]]
    due = [(t, v) for t, v in burst_schedule(seed) if 0 < t < END_MS - 1.5 * DT_MS]   # (a call reads DT_MS before its time)
    if [(t, v) for t, v, _ in made] != due or any(abs(now - t) > 0.5 * DT_MS for t, _, now in made):
        raise SystemExit(f"{history.stem}: the burst signal wasn't played as scheduled")


def replays_exactly(r, label: str, history: Path) -> bool:
    """The beta the controller read, fed through a fresh one, gives the logged commands."""
    if history.exists():
        xs = [h["beta_arv"] for h in json.loads(history.read_text())][:len(r.steps["mu_mA"])]
    else:   # (set 0's SiLIF runs log their own input)
        xs = r.steps["x1_in"]
    c = sq.make_controller(label)
    c.reset(0)
    return all(x is not None and c.act(Observation(0.0, sq.PERIOD_S, {"beta_arv": np.array([x])}, {})).amplitude == mu
               for x, mu in zip(xs, r.steps["mu_mA"], strict=True))


def with_trace(m: dict, amp: np.ndarray) -> dict:
    return {**m, "beta_left_pct": m["se_printed"] * m["power_uW"], "amp_zero_pct": 100.0 * float(np.mean(amp == 0)),
            "amp_jump_mA": float(np.mean(np.abs(np.diff(amp))))}


def neuron_numbers(arm: str, seed: int, out: Path, saved: str, rows) -> dict[str, dict]:
    runs = {lab: neuron_run(lab, arm, seed, out, saved) for lab in dict.fromkeys(("off", "open_loop", *rows))}
    amp = {k: np.array(r.steps["delivered_mA"], float) for k, r in runs.items()}
    m = sq.measures(amp, {k: np.array(r.steps["beta_end"], float) for k, r in runs.items()})
    return {k: with_trace(m[k], amp[k]) for k in runs}


def twin_numbers(dirs, arm: str, seeds, rows) -> list[dict[str, dict]]:
    got: dict[int, dict] = {}
    for d in dirs:
        scores = sq.load(d)
        for path in sorted(Path(d).glob("seeds*/table.npz")):
            with np.load(path) as z:
                for x, a in zip(z["labels"], z["amp"]):
                    lab, s, ar = str(x).split("/")
                    if ar == arm and int(s) in seeds and lab in rows:
                        if lab in got.setdefault(int(s), {}):
                            raise SystemExit(f"{x} is in two twin folders")
                        got[int(s)][lab] = with_trace(scores[arm, int(s)][lab], a)
    if sorted(got) != list(seeds) or any(set(v) != set(rows) for v in got.values()):
        raise SystemExit(f"the twin folders don't hold seeds {list(seeds)} of {list(rows)}")
    return [got[s] for s in seeds]


# ---------------------------------------------------------------- the rules


def allowed_multiples(rows, alpha: float, n_twin: int) -> dict[tuple[str, str], float]:
    """(row, number) -> how many twin seed sd the means may differ by."""
    items = [(row, item) for row in rows for item in ITEMS[row]]
    return {(row, k): float(stats.t.ppf(1 - alpha / len(items) / len(item) / 2, n_twin - 1)) * math.sqrt(1 / len(SEEDS) + 1 / n_twin)
            for row, item in items for k in item}


def judge(neuron: list[dict], twin: list[dict], rows, alpha: float, sized_for=None) -> dict:
    """``sized_for``: the rows the limits were frozen for, when fewer are judged."""
    mult, out = allowed_multiples(sized_for or rows, alpha, len(twin)), {}
    for row in rows:
        for k in dict.fromkeys((*(k for item in ITEMS[row] for k in item), *REPORTED)):
            t, n = np.array([m[row][k] for m in twin]), np.array([m[row][k] for m in neuron])
            x = {"twin_mean": float(t.mean()), "twin_sd": float(t.std(ddof=1)), "neuron": n.tolist(),
                 "neuron_mean": float(n.mean()), "gap": float(n.mean() - t.mean())}
            if (row, k) in mult:
                x["allowed"] = max(mult[row, k] * x["twin_sd"], FLOOR * abs(x["twin_mean"]))
                x["agrees"] = bool(abs(x["gap"]) <= x["allowed"])
            out[f"{row}.{k}"] = x
    return {"rows": out, "verdict": "agrees" if all(x.get("agrees", True) for x in out.values()) else "disagrees"}


def near_paper(bursts: list[dict], constant: list[dict]) -> dict:
    """The five printed baseline numbers: within ``NEAR`` of the paper with bursts, and closer than constant drive."""
    out = {}
    for (row, k), p in PAPER.items():
        b, c = (float(np.mean([m[row][k] for m in ms])) for ms in (bursts, constant))
        out[f"{row}.{k}"] = {"paper": p, "bursts": b, "constant": c, "within": bool(abs(b / p - 1) <= NEAR),
                             "closer": bool(abs(math.log(b / p)) < abs(math.log(c / p)))}
    return {**out, "holds": all(v["within"] for v in out.values()) and sum(v["closer"] for v in out.values()) >= 4}


def set2_may_run(out: Path) -> None:
    """Set 2's gates: set 1 agreed, and every proof about the burst drive passed (``prove`` leaves NAME.ok)."""
    v = out / "verdict-set1.json"
    if not v.exists() or json.loads(v.read_text())["verdict"] != "agrees":
        raise SystemExit("set 2 needs set 1 to agree")
    missing = [p for p in PROOFS if not (out / "proofs" / f"{p}.ok").exists()]
    if missing:
        raise SystemExit(f"set 2 needs the proofs {missing}")


def judge_set(name: str, twin_dirs, saved: str, out: Path) -> dict:
    if name.startswith("2"):
        set2_may_run(out)
    if name == "2-baselines":      # without SiLIF's runs; the limits stay set 2's
        arm, full, alpha, seeds = SETS["2"]
        rows = tuple(r for r in full if r != "silif")
        twin = twin_numbers(twin_dirs, arm, seeds, rows)
        neuron = [neuron_numbers(arm, s, out, saved, rows) for s in SEEDS]
        return {"set": name, "arm": arm, "twin_seeds": len(twin), "neuron_seeds": list(SEEDS),
                **judge(neuron, twin, rows, alpha, sized_for=full),
                "near_paper": near_paper(neuron, [neuron_numbers("constant", s, out, saved, rows) for s in SEEDS])}
    if name == "2-silif":          # SiLIF's burst runs on their own: a check of the simulator, at set 2's limits
        arm, full, alpha, seeds = SETS["2"]
        twin = twin_numbers(twin_dirs, arm, seeds, full)
        neuron = [neuron_numbers(arm, s, out, saved, full) for s in SEEDS]
        return {"set": name, "arm": arm, "twin_seeds": len(twin), "neuron_seeds": list(SEEDS),
                **judge(neuron, twin, ("silif",), alpha, sized_for=full)}
    arm, rows, alpha, seeds = SETS[name]
    twin = twin_numbers(twin_dirs, arm, seeds, rows)
    neuron = [neuron_numbers(arm, s, out, saved, rows) for s in SEEDS]
    res = {"set": name, "arm": arm, "twin_seeds": len(twin), "neuron_seeds": list(SEEDS), **judge(neuron, twin, rows, alpha)}
    if name == "2":
        res["near_paper"] = near_paper(neuron, [neuron_numbers("constant", s, out, saved, rows) for s in SEEDS])
    return res


def limits(name: str, twin_dirs) -> str:
    """The rule in numbers, from the twin alone."""
    arm, rows, alpha, seeds = SETS[name]
    twin = twin_numbers(twin_dirs, arm, seeds, rows)
    lines = []
    for (row, k), m in allowed_multiples(rows, alpha, len(twin)).items():
        v = np.array([t[row][k] for t in twin])
        lines.append(f"| {row} | {k} | {v.mean():.3f} | {v.std(ddof=1):.3f} | {max(m * v.std(ddof=1), FLOOR * abs(v.mean())):.3f} |")
    return "\n".join(["| Row | Number | Twin mean | Seed sd | Allowed gap |", "| --- | --- | --- | --- | --- |", *lines])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r, u, j, li, pr = (sub.add_parser(x) for x in ("run", "reuse", "judge", "limits", "prove"))
    pr.add_argument("--what", choices=PROOFS, required=True)
    for p in (r, u, j, pr):
        p.add_argument("--out", type=Path, default=OUT)
    for p in (r, u, pr):
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--ss-root")
    r.add_argument("--label", choices=tuple(ITEMS), required=True)
    r.add_argument("--arm", choices=tuple(ARM_TAG), required=True)
    u.add_argument("--label", choices=("off", "open_loop"), required=True)
    for p in (u, j, pr):
        p.add_argument("--saved", required=True)
    j.add_argument("--set", choices=(*SETS, "2-baselines", "2-silif"), required=True)
    li.add_argument("--set", choices=tuple(SETS), required=True)
    for p in (j, li):
        p.add_argument("--twin", nargs="+", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a.label, a.arm, a.seed, a.out, a.ss_root)
    if a.cmd == "reuse":
        return reuse(a.label, a.seed, a.saved, a.out, a.ss_root)
    if a.cmd == "prove":
        ok = a.out / "proofs" / f"{a.what}.ok"
        ok.unlink(missing_ok=True)
        prove(a.what, a.seed, a.out, a.saved, a.ss_root)
        return ok.touch()
    if a.cmd == "limits":
        return print(limits(a.set, a.twin))
    res = judge_set(a.set, a.twin, a.saved, a.out)
    (a.out / f"verdict-set{a.set}.json").write_text(json.dumps(res, indent=1))
    for k, x in res["rows"].items():
        tail = f"allowed +-{x['allowed']:.3f}  {'agrees' if x['agrees'] else 'DISAGREES'}" if "allowed" in x else "(reported)"
        print(f"{k:24s} twin {x['twin_mean']:8.3f} +-{x['twin_sd']:.3f}  NEURON {np.round(x['neuron'], 3)} mean {x['neuron_mean']:8.3f}  "
              f"gap {x['gap']:+.3f}  {tail}")
    if "near_paper" in res:
        print("near_paper", json.dumps(res["near_paper"]))
    print("verdict:", res["verdict"])


if __name__ == "__main__":
    main()
