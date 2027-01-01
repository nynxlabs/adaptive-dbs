# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""NEURON check of the GPU twin for the varying-beta experiment (``adapters/scenarios/varying_beta.py``, our own
study), on the original Fleming 2020 circuit. The rule was fixed before any run.

    uv run python -m extras.fleming2020.varying_beta_neuron run --task dual_lif --seed 0     # resumes
    uv run python -m extras.fleming2020.varying_beta_neuron judge --twin DIR [DIR ...] --grid DIR

Tasks: the step arm for ``off``, ``onoff_lif``, ``self_tuning`` (first 40 s) and ``dual_lif`` (60 s), and
``off_mid``, DBS off at a fixed 0.230 nA for 30 s. Bias levels go to the model in nA (``stepper.py`` takes them),
so "low" here is 0.225 nA, not the self-tuning scenario's 0.218.

``judge``: per number, |NEURON mean - twin mean| may be at most t x twin seed sd x sqrt(1/n_neuron + 1/n_twin), t two-sided
at 5 % over ``N_JUDGED`` numbers (Bonferroni): the 13 here and 3 of one more controller, which was run and isn't here yet. Seeds aren't paired: the same seed number gives
unrelated draws on the two simulators.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from adapters.interface import Observation
from adapters.scenarios import varying_beta as vb
from adapters.scenarios.fleming2020_selftuning import Scenario, load_result, run_scenario
from extras.fleming2020.plant import ROOT, FlemingPlant

OUT = ROOT / "runs" / "varying-beta" / "neuron"
STEP = {"off": 40.0, "onoff_lif": 40.0, "self_tuning": 40.0, "dual_lif": 60.0}
MID_S = 30.0
UP_W, DOWN_W, MID_W = (13.0, 30.0), (33.0, 40.0), (10.0, 30.0)
SEEDS = (0, 1)


def protocol(task: str) -> tuple[str, str, dict[str, float], Scenario]:
    """(arm, controller, level -> nA, scenario) of a task."""
    if task == "off_mid":
        arm, label, levels, drive, length = "mid", "off", {"low": vb.MID_NA}, ((0.0, "low"),), MID_S
    else:
        arm, label, length = "step", task, STEP[task]
        levels, drive = {"low": vb.LOW_NA, "high": vb.SCRIPT_NA}, ((0.0, "low"), (vb.RISE_S, "high"), (vb.FALL_S, "low"))
    return arm, label, levels, Scenario(id=f"vb-{arm}{length:g}s", title="Varying beta (our own study)",
                                        target_uV=((0.0, vb.TARGET_UV),), drive=drive,
                                        impedance_kohm=((0.0, vb.Z_KOHM),), duration_s=length)


def run(task: str, seed: int) -> None:
    from pawtrace.checkpoint import for_run
    _, label, levels, sc = protocol(task)
    rid, seen = f"{task}-s{seed}", []

    def factory(drive):  # the drive schedule goes to the model in nA (FlemingPlant itself checks names only)
        plant = FlemingPlant(seed, drive, max_duration_s=sc.duration_s, out=OUT / "model" / rid)
        plant.drive_schedule = tuple((t, levels[level]) for t, level in drive)
        seen.append(plant)
        return plant

    r = run_scenario(factory, vb.make_controller(label), sc, seed=seed, out_dir=OUT, run_id=rid,
                     impedance_mode="current", z0_kohm=vb.Z_KOHM, signal_map={}, to_uV=vb.TO_UV,
                     meta={"study": "varying-beta", "task": task, "levels_nA": levels},
                     checkpoints=for_run(default_root=str(OUT / "checkpoints"), every_s=1800.0, keep=2))
    ran = [p for p in seen if p.history]
    if ran:  # (none: the finished run was reused)
        (OUT / f"{rid}.bias.json").write_text(json.dumps([h["bias_nA"] for h in ran[-1].history[1:]]))
    elif not (OUT / f"{rid}.bias.json").exists():
        raise SystemExit(f"{rid} is finished but its bias log was lost (killed between the two writes): move {rid}.json away and rerun")
    series(task, seed)
    print("complete:", r.complete)


def series(task: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(amp mA, beta uV) of a finished run whose bias followed the protocol and whose commands follow from its beta."""
    arm, label, _, sc = protocol(task)
    rid, n = f"{task}-s{seed}", int(round(sc.duration_s / vb.PERIOD_S))
    r = load_result(OUT / f"{rid}.json")
    if not r.complete or r.n_steps != n:
        raise SystemExit(f"{rid} isn't a finished {sc.duration_s:g} s run")
    if json.loads((OUT / f"{rid}.bias.json").read_text()) != [vb.bias_at(arm, k * vb.PERIOD_S) for k in range(n)]:
        raise SystemExit(f"{rid}: the model's bias didn't follow the protocol")
    c = vb.make_controller(label)
    c.reset(0)
    for x, mu in zip(r.steps["x1_in"], r.steps["mu_mA"], strict=True):
        # (a constant controller's input isn't logged; it doesn't read it)
        if c.act(Observation(0.0, vb.PERIOD_S, {"beta_arv": np.array([] if x is None else [x])}, {})).amplitude != mu:
            raise SystemExit(f"{rid}: the logged commands don't follow from the logged beta")
    amp, beta = r.column("delivered_mA"), r.column("beta_end") * vb.TO_UV
    if not (np.isfinite(amp).all() and np.isfinite(beta).all()):
        raise SystemExit(f"{rid}: missing values")
    return amp, beta


# ---------------------------------------------------------------- the judgment


def numbers(task: str, amp: np.ndarray, beta: np.ndarray) -> dict[str, float]:
    if task == "off_mid":
        return {"beta 10-30 s, uV": float(vb.window(beta, MID_W).mean())}
    if task == "off":
        return {"beta 13-30 s, uV": float(vb.window(beta, UP_W).mean()), "beta 33-40 s, uV": float(vb.window(beta, DOWN_W).mean())}
    out = {"above 13-30 s, %": vb.above_pct(vb.window(beta, UP_W)), "power 13-30 s, %": vb.power_pct(vb.window(amp, UP_W)),
           "power 33-40 s, %": vb.power_pct(vb.window(amp, DOWN_W))}
    if task == "dual_lif":
        out["power 50-60 s, %"] = vb.power_pct(vb.window(amp, vb.END_W))
    return out


TASKS = ("off", "off_mid", "onoff_lif", "dual_lif", "self_tuning")
N_JUDGED = 2 + 1 + 3 + 4 + 3 + 3


def judge(neuron: dict[str, list[dict]], twin: dict[str, list[dict]]) -> dict:
    """{task: one dict of numbers per seed} on each side -> rows and a verdict."""
    from scipy import stats
    rows = []
    for task, per_seed in neuron.items():
        for k in per_seed[0]:
            x, y = np.array([m[k] for m in per_seed]), np.array([m[k] for m in twin[task]])
            t = float(stats.t.ppf(1 - 0.05 / N_JUDGED / 2, y.size - 1))
            allowed = t * float(y.std(ddof=1)) * math.sqrt(1 / x.size + 1 / y.size)
            gap = float(x.mean() - y.mean())
            rows.append({"task": task, "number": k, "neuron": x.tolist(), "neuron_mean": float(x.mean()), "twin_mean": float(y.mean()),
                         "twin_sd": float(y.std(ddof=1)), "n_twin": int(y.size), "gap": gap, "allowed": allowed,
                         "agrees": bool(abs(gap) <= allowed)})
    return {"rows": rows, "verdict": "agrees" if all(r["agrees"] for r in rows) else "disagrees"}


def twin_series(dirs: list[str], grid: str) -> dict:
    """The twin's copies as (arm, label, seed) -> (amp mA, beta uV): its step batch and the saved 0.230 nA DBS-off runs."""
    out = {}
    for path in sorted(p for d in dirs for p in Path(d).glob("seeds*/table.npz")):
        m = json.loads((path.parent / "table.json").read_text())
        if m["twin_dirty"] or m["root_dirty"] or m["code_changed_during_run"]:
            raise SystemExit(f"{path} ran on uncommitted code")
        with np.load(path) as z:
            amp, beta = z["amp"], z["beta_end"] * vb.TO_UV
            for i, x in enumerate(z["labels"]):
                arm, c, s = str(x).split("/")
                out[arm, c, int(s)] = (amp[i], beta[i])
    for path in sorted(Path(grid).glob("seeds*/table.npz")):
        with np.load(path) as z:
            beta = z["beta_end"] * vb.TO_UV
            for i, x in enumerate(z["labels"]):
                base, _, variant = str(x).partition("@")
                if base.startswith("off/") and variant == "D0.2300-T5":
                    out["grid", "off", int(base.split("/")[1])] = (np.zeros(beta.shape[1]), beta[i])
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r, j = sub.add_parser("run"), sub.add_parser("judge")
    r.add_argument("--task", required=True, choices=(*STEP, "off_mid"))
    r.add_argument("--seed", type=int, required=True)
    j.add_argument("--twin", required=True, nargs="+")
    j.add_argument("--grid", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a.task, a.seed)
    path = OUT / "verdict.json"
    if path.exists():
        raise SystemExit(f"{path} exists: judged once")
    both = twin_series(a.twin, a.grid)
    twin, need = {}, {"off_mid": 16}
    for task in TASKS:
        arm, label = ("grid", "off") if task == "off_mid" else ("step", task)
        twin[task] = [numbers(task, *v) for (x, c, _), v in sorted(both.items()) if (x, c) == (arm, label)]
        if len(twin[task]) != need.get(task, 12):
            raise SystemExit(f"{task}: {len(twin[task])} twin copies, expected {need.get(task, 12)}")
    neuron = {task: [numbers(task, *series(task, s)) for s in SEEDS] for task in TASKS}
    out = {"n_judged_in_all": N_JUDGED, **judge(neuron, twin)}
    path.write_text(json.dumps(out, indent=1))
    for x in out["rows"]:
        print(f"{x['task']:12s} {x['number']:18s} twin {x['twin_mean']:8.3f} +-{x['twin_sd']:.3f}  NEURON {np.round(x['neuron'], 3)}  "
              f"gap {x['gap']:+.3f}  allowed +-{x['allowed']:.3f}  {'agrees' if x['agrees'] else 'DISAGREES'}")
    print("verdict:", out["verdict"])
    for s in SEEDS:
        print(f"dual_lif seed {s}: first at 0.4 mA or less {vb.first_down_s(series('dual_lif', s)[0]):.1f} s after beta falls")


if __name__ == "__main__":
    main()
