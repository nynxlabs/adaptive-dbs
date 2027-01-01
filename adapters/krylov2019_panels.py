"""pawtrace panel entries for Krylov, Dylov & Rosenblum 2019 (`fn(config, seed) -> series`).

unstimulated   both ensembles left alone: mean field, period, growth with coupling, finite-size spread
suppression    the PPO controller trained and played at the paper's settings, over `repeats` trainings. Not run yet

A repeat is one training with its own ensemble, start and networks: seeds seed, seed + 1, ...
Trained networks are kept under runs/krylov2019-cache/, keyed by their settings, the code, the device and the
JAX version. An interrupted panel keeps its finished trainings and continues the others from their last
saved point (every PIECE updates); on a CPU the result is the same as without a stop. KRYLOV2019_WORKERS sets how
many trainings run at once, one CPU thread each; KRYLOV2019_DEVICE=gpu trains all repeats of a setting
together on the GPU instead. `suppression` needs JAX, on a CPU too: `uv sync --group gpu`. Only
`unstimulated` has been run: no training has.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from adapters.krylov2019 import SETTINGS, Protocol, Setting, measures, play
from plants.parkinsons.krylov2019 import BVDP, HR, Ensemble
from plants.parkinsons.krylov2019 import analysis as an

ROOT = Path(__file__).resolve().parents[1]
PIECE = 625       # updates between saved points: 80 000 pulses, about a minute or less of training
CODE = ("plants/parkinsons/krylov2019/params.py", "plants/parkinsons/krylov2019/model.py",
        "plants/parkinsons/krylov2019/controlled.py", "controllers/parkinsons/krylov2019/config.py",
        "adapters/krylov2019.py", "adapters/krylov2019_jax.py")


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


# ---------------------------------------------------------------- without stimulation


def _alone(params, seed: int, spinup: float, duration: float) -> tuple[np.ndarray, np.ndarray]:
    e = Ensemble(params, seed)
    e.advance(np.zeros(round(spinup / params.dt)))
    return e.advance(np.zeros(round(duration / params.dt)))


def unstimulated(config: dict, seed: int) -> dict:
    """Means over `ensembles` draws, except where the name says otherwise."""
    seeds = range(seed, seed + config["ensembles"])
    span = (config["spinup"], config["duration"])
    scale = config.get("size_scale", 1.0)         # below 1 in the wiring check only
    bvdp, hr = (replace(p, n=round(p.n * scale)) for p in (BVDP, HR))

    def mean(f, runs):
        return float(np.mean([f(x) for x, _ in runs]))

    out, sd = {}, []
    for eps in config["bvdp_eps"]:
        runs = [_alone(replace(bvdp, eps=eps), s, *span) for s in seeds]
        out[f"bvdp.{eps:g}.X"] = mean(np.mean, runs)
        out[f"bvdp.{eps:g}.Y"] = float(np.mean([y.mean() for _, y in runs]))
        out[f"bvdp.{eps:g}.std"] = mean(np.std, runs)
        out[f"bvdp.{eps:g}.period_steps"] = mean(an.period_steps, runs)
        out[f"bvdp.{eps:g}.cycle_height_sd"] = mean(an.cycle_height_sd, runs)
        sd.append(out[f"bvdp.{eps:g}.std"])
    sizes = [round(n * scale) for n in config["sizes"]]
    spread = [mean(np.std, [_alone(replace(bvdp, eps=0.0, n=n), s, *span)
                            for s in range(seed, seed + config["size_ensembles"])]) for n in sizes]
    out["finite_size_slope"] = float(np.polyfit(np.log(sizes), np.log(spread), 1)[0])
    out["chaotic_over_regular"] = out["bvdp.0.02.cycle_height_sd"] / out["bvdp.0.03.cycle_height_sd"]
    for eps in config["hr_eps"]:
        runs = [_alone(replace(hr, eps=eps), s, *span) for s in seeds]
        out[f"hr.{eps:g}.X"] = mean(np.mean, runs)
        out[f"hr.{eps:g}.std"] = mean(np.std, runs)
        out[f"hr.{eps:g}.period_steps"] = mean(an.period_steps, runs)
    return {"features": _table(out),
            "growth": {"x": list(config["bvdp_eps"]), "y": sd},
            "finite_size": {"x": sizes, "y": spread}}


# ---------------------------------------------------------------- with the controller


def _setting(config: dict, name: str) -> tuple[Setting, object]:
    s = SETTINGS[name]
    if "toy" in config:                      # wiring check: made-up size, coupling and times
        t = config["toy"]
        s = replace(s, ensemble=replace(s.ensemble, n=t["n"], eps=t["eps"]), protocol=Protocol(**t["protocol"]))
    return s, s.ppo(**config.get("ppo", {}))


def _device() -> str:
    return os.environ.get("KRYLOV2019_DEVICE", "cpu")


def _file(name: str, setting: Setting, cfg, seed: int) -> Path:
    key = json.dumps([asdict(setting), asdict(cfg), _device(), version("jax")], sort_keys=True).encode()
    for f in CODE:
        key += (ROOT / f).read_bytes()
    folder = Path(os.environ.get("KRYLOV2019_CACHE", ROOT / "runs/krylov2019-cache"))
    return folder / f"{name}-{seed}-{hashlib.sha256(key).hexdigest()[:16]}.npz"


def _train(name: str, setting: Setting, cfg, seeds: list[int], cpu: bool) -> None:
    """Train the repeats `seeds` side by side and write one file each."""
    if cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    import jax

    jax.config.update("jax_enable_x64", True)
    from adapters.krylov2019_jax import Trainer

    tr = Trainer(setting, cfg, seeds)
    total = cfg.total_steps // cfg.n_steps
    # one saved point per group of repeats; the first repeat's file name already holds the settings and the code
    first = _file(name, setting, cfg, seeds[0])
    group = hashlib.sha256(json.dumps(seeds).encode()).hexdigest()[:8]
    point = first.with_name(f"{first.stem}-{group}.part")
    first.parent.mkdir(parents=True, exist_ok=True)
    rewards = tr.restore(point) if point.exists() else np.zeros((0, len(seeds)), np.float32)
    while len(rewards) < total:
        rewards = np.concatenate([rewards, tr.run(min(total - len(rewards), PIECE))])
        tr.save(point, rewards)
    params = jax.tree.map(np.asarray, tr.carry["params"])
    for i, s in enumerate(seeds):
        arrays = {"log_std": params["log_std"][i], "reward": rewards[:, i]}
        for net in ("actor", "critic"):
            for j, (w, b) in enumerate(params[net]):
                arrays[f"{net}.{j}.w"], arrays[f"{net}.{j}.b"] = w[i], b[i]
        f = _file(name, setting, cfg, s)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as out:
            np.savez(out, **arrays)
        os.replace(tmp, f)
    point.unlink()


def _load(f: Path, cfg):
    from adapters.krylov2019_jax import to_learner

    d = np.load(f)
    layers = range(len(cfg.hidden) + 1)
    return to_learner({"log_std": d["log_std"], **{
        net: [(d[f"{net}.{j}.w"], d[f"{net}.{j}.b"]) for j in layers] for net in ("actor", "critic")}}, cfg), d["reward"]


def suppression(config: dict, seed: int) -> dict:
    """<setting>.<measure> is the mean over the repeats and <setting>.<measure>_sd their spread, as the
    paper reports them. Heights are drawn from the policy; `mean.<measure>` plays its mean instead."""
    seeds = list(range(seed, seed + config["repeats"]))
    plan = {name: _setting(config, name) for name in config["settings"]}
    todo = {name: [s for s in seeds if not _file(name, *plan[name], s).exists()] for name in plan}
    if _device() == "gpu":
        for name, missing in todo.items():
            if missing:
                _train(name, *plan[name], missing, cpu=False)
    elif any(todo.values()):
        with ProcessPoolExecutor(int(os.environ.get("KRYLOV2019_WORKERS", 1)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            for job in [pool.submit(_train, n, *plan[n], [s], True) for n, m in todo.items() for s in m]:
                job.result()

    table, each, learning = {}, {}, {}
    for name, (setting, cfg) in plan.items():
        rows, curves = [], []
        for s in seeds:
            learner, reward = _load(_file(name, setting, cfg, s), cfg)
            row = measures(setting, play(setting, cfg, learner, s))
            row.update({f"mean.{k}": v for k, v in measures(setting, play(setting, cfg, learner, s, sample=False)).items()})
            x, _ = _alone(replace(setting.ensemble, eps=0.0), s, setting.protocol.on,
                          setting.protocol.off - setting.protocol.steady)
            row["over_finite_size"] = row["std_during"] / float(x.std())
            rows.append(row)
            curves.append(reward)
        for k in rows[0]:
            v = [r[k] for r in rows]
            table[f"{name}.{k}"] = np.mean(v)
            table[f"{name}.{k}_sd"] = np.std(v, ddof=1) if len(v) > 1 else 0.0
        each[f"{name}.S"] = {"x": seeds, "y": [r["S"] for r in rows]}
        each[f"{name}.X0"] = {"x": seeds, "y": [r["X0"] for r in rows]}
        blocks = np.array_split(np.mean(curves, 0), min(100, len(curves[0])))
        learning[f"{name}.reward"] = {"x": list(range(len(blocks))), "y": [float(b.mean()) for b in blocks]}
    return {"features": _table(table), **each, **learning}
