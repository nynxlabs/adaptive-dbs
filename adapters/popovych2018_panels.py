"""pawtrace panel entries for Popovych & Tass 2018 (`fn(config, seed) -> series`).

ms-nostim   the network without stimulation at its three couplings (Fig. 1, S1)
ms-smooth   smooth multisite delayed feedback, direct and differential, at the delays the text
            describes (Fig. 3B-D, 9C-D)

Neither has been run yet. The paper's pulsatile conditions aren't here: we haven't found the pulse's rate, widths and
phase ratio in it. Conditions run on `networks` draws of the cells (the wave-free ones that `networks_files` names a list
for, else seeds seed, seed + 1, ...); finished runs are kept under runs/popovych2018-cache/.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from adapters import run_pool, wave_free

CODE = ("plants/parkinsons/popovych2019/params.py", "plants/parkinsons/popovych2019/model.py",
        "plants/parkinsons/popovych2019/controlled.py", "plants/parkinsons/popovych2018/params.py",
        "plants/parkinsons/popovych2019/analysis.py", "plants/parkinsons/popovych2018/analysis.py",
        "plants/parkinsons/popovych2018/controlled.py", "controllers/parkinsons/popovych2018/multisite_feedback.py",
        "adapters/popovych2018_panels.py", "adapters/run_pool.py", "adapters/interface.py", *wave_free.CODE)
TASK_KEYS = ("spinup_s", "t_stim_s", "t_from_s", "t_end_s", "min_silence_ms", "other_silences_ms")


def _spun_up(task: dict) -> tuple[np.ndarray, np.ndarray]:
    """The network's state after its unstimulated spin-up, shared by every run of that network."""
    from plants.parkinsons.popovych2018 import params

    d = wave_free.spun_up(getattr(params, task["network"]), task["network_seed"], task["spinup_s"], task["folder"])
    return d["y"], d["f"]


def simulate(task: dict) -> dict:
    """One run: K is 0 until t_stim_s, then the condition's; the measures over [t_from_s, t_end_s]."""
    from adapters.interface import StimCommand
    from controllers.parkinsons.popovych2018 import MultisiteFeedback
    from plants.parkinsons.popovych2018 import MultisiteConfig, MultisitePlant, params
    from plants.parkinsons.popovych2018 import analysis as an18
    from plants.parkinsons.popovych2019 import Network
    from plants.parkinsons.popovych2019 import analysis as an
    from plants.parkinsons.popovych2019.controlled import LFP

    net, seed = getattr(params, task["network"]), task["network_seed"]
    y, f = _spun_up(task)
    a, b, K = task["t_from_s"], task["t_end_s"], task["K"]
    amount = 0.0
    if K:
        law = MultisiteFeedback(task["tau_ms"], differential=task["differential"], rate_hz=13000.0)
        plant = MultisitePlant(law, MultisiteConfig(network=net), seed=seed, spun_up={seed: (y, f)})
        plant.step(task["t_stim_s"], StimCommand(on=False))
        first = plant.step(a - task["t_stim_s"], StimCommand(amplitude=K, on=True)) if a > task["t_stim_s"] else None
        del first
        lfp = plant.step(b - a, StimCommand(amplitude=K, on=True)).observation.values[LFP]
        amount = plant.amount[-1]
        t, c = plant.spikes()
    else:                                            # nothing to feed back: the bare network, in one-second pieces
        bare = Network(net, seed=seed)
        bare.y[:], bare.f[:] = y, f
        parts = [bare.advance(np.zeros(round(s * 65000))) for s in [1.0] * int(b) + ([b % 1] if b % 1 else [])]
        lfp = np.concatenate([p[0] for p in parts])[round(a * 13000):]
        t, c = (np.concatenate([p[i] for p in parts]) for i in (2, 3))
    n = net.n
    t, c = t[c < n], c[c < n]
    grid = np.arange(a * 1000.0, b * 1000.0, 10.0)

    def measure(silence_ms: float) -> tuple[dict, float, np.ndarray, list]:
        on = an.burst_onsets(t, c, n, silence_ms)
        psi = an18.phases(on, grid)
        r, share = an18.order_parameters(psi)
        return r, share, psi, [o[(o >= a * 1000) & (o < b * 1000)] for o in on]

    r, share, psi, on = measure(task["min_silence_ms"])
    rates = an18.burst_rates_hz(on)
    period = 1000.0 / float(np.nanmean(rates)) if np.isfinite(rates).any() else float("nan")
    shift, within = an18.two_group_shift_ms(psi, period)
    return {
        "R1": r[1], "R2": r[2], "R4": r[4], "phase_coverage": share,
        "wave_share": wave_free.wave_share(an.burst_onsets(t, c, n, task["min_silence_ms"]), a, b),
        "R1_other_silences": {f"{q:g}": measure(q)[0][1] for q in task["other_silences_ms"]},
        "burst_hz": float(np.nanmean(rates)), "burst_hz_sd": float(np.nanstd(rates)), "period_two": an18.period_two(on),
        "period_ms": an.lfp_period_ms(lfp, 1 / 13), "shift_ms": shift, "half_coherence": within, "amount": amount,
        "stn_rate_hz": float((t >= a * 1000).sum() / n / (b - a)),
    }


def tasks_for(config: dict, seed: int, cond: dict) -> list[dict]:
    from plants.parkinsons.popovych2018 import params

    keys = {k: config[k] for k in TASK_KEYS} | {"folder": str(_folder())}
    return [{**keys, "network": cond["network"], "K": cond["K"], "tau_ms": cond.get("tau_ms"),
             "differential": cond.get("differential", False), "network_seed": s}
            for s in wave_free.network_seeds(config, cond["network"], getattr(params, cond["network"]), seed)]


def _folder() -> Path:
    return Path(os.environ.get("POPOVYCH2018_CACHE", run_pool.ROOT / "runs/popovych2018-cache"))


def conditions(config: dict, seed: int) -> dict:
    """Every condition's measures, averaged over its networks, and each network's own R1."""
    tasks = {c["name"]: tasks_for(config, seed, c) for c in config["conditions"]}
    res = run_pool.run_all(simulate, tasks, folder=_folder(), code=run_pool.code_hash(CODE), size=lambda t: t["t_end_s"],
                           before=_spun_up, shared=lambda t: [t["network"], t["network_seed"]])
    f = {}
    for name, runs in res.items():
        for key, v in runs[0].items():
            if isinstance(v, dict):
                for q in v:
                    f[f"{name}.R1_silence{q}"] = float(np.mean([r[key][q] for r in runs]))
            else:
                f[f"{name}.{key}"] = float(np.mean([r[key] for r in runs]))
        for i, r in enumerate(runs):
            f[f"{name}.net{i}.R1"] = r["R1"]
    return {"features": {"x": list(f), "y": [float(v) for v in f.values()], "kind": "table"}}
