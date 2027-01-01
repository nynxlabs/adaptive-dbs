"""The parity and speed runs pre-registered in plants/parkinsons/vanalbada2009/PARITY.md: the JAX plant
and closed loop against the NumPy reference.

    python -m adapters.grado2018_parity same-noise | stats | speed [--smoke] [--extension]

It sits here because it needs the plant and the controller's inner loop. Results go to
runs/vanalbada2009_parity/ (gitignored). Don't change a constant here after a run.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from plants import light_parity as lp  # first of ours: jax_setup comes with grado2018_jax
from adapters import grado2018 as ref
from adapters import grado2018_jax as jx
from controllers.parkinsons.grado2018.inner import power_db
from plants.parkinsons.vanalbada2009 import BGTCS, full_parkinsonian, healthy
from plants.parkinsons.vanalbada2009.jaxfield import BGTCSJax

PLANT = "vanalbada2009"
# the settings of our first scored runs (controllers/parkinsons/grado2018/README.md); the rest are ADCConfig's defaults
CFG = ref.ADCConfig(mv_per_ma=0.042, bounds={"phase": (0.0, 2 * np.pi), "threshold_db": (-60.0, -25.0), "amplitude_ma": (0.0, 5.0)})
SEEDS = {"same-noise": 7000, "stats": 7100, "extension": 7200, "smoke": 1000}
# (b): phase (rad), threshold (dB), amplitude (mA)
CONDITIONS = {
    "off": (0.0, np.inf, 0.0),
    "suppress": (2.06, -60.0, 2.37),
    "suppress_strong": (2.06, -60.0, 5.0),
    "suppress_weak": (2.06, -60.0, 1.0),
    "enhance": (2.06 + np.pi, -60.0, 2.37),
    "threshold_mid": (2.06, -42.0, 2.37),
    "threshold_high": (2.06, -36.0, 2.37),
    "wrap": (0.0, -60.0, 2.37),
}
N_SETTINGS, SPREAD = 16, 0.10
MAX_FLOOR = 1e-3         # mV: above this a case can't tell the two versions apart


def random_points(n: int, seed: int) -> np.ndarray:
    lo, hi = CFG.bounds_array().T
    return np.random.default_rng(seed).uniform(lo, hi, (n, 3))


def random_settings(n: int) -> list:
    """Full PD with every connection strength, sigma and the brainstem drive scaled by independent
    uniform factors in 1 +- 0.10."""
    rng, p = np.random.default_rng(SEEDS["same-noise"] + 1), full_parkinsonian()
    f = lambda: rng.uniform(1 - SPREAD, 1 + SPREAD)
    return [p.with_changes(nu={k: v * f() for k, v in p.nu.items()}, sigma=p.sigma * f(), phi_n=p.phi_n * f()) for _ in range(n)]


# ------------------------------------------------------------------ (a)
def np_trace(params, theta, seed, steps: int, n: int, ulp: bool):
    """GPi potential at every step (steps, n), and pulses: the reference, closed loop when theta is given."""
    m = BGTCS(params, n=n, dt=CFG.dt, noise_sd=CFG.noise_sd, rng=np.random.default_rng(seed))
    stim = ref.make(CFG, n, np.random.default_rng(0))[1]
    kick, x = np.random.default_rng(1), np.empty((steps, n))
    for k in range(steps):
        m.step(None if theta is None else stim.step(m.lfp(), *theta.T)[0])
        if ulp:
            for a in (m.V, m.dV, m.pe, m.dpe):
                lp.nudge(a, kick)
        x[k] = m.lfp()
    return x, stim.pulses.copy()


def jx_trace(params, theta, rng, steps: int, n: int, platform: str):
    if theta is None:
        m = BGTCSJax(params, n, dt=CFG.dt, noise_sd=CFG.noise_sd, rng=rng, platform=platform)
        return m.run(steps)["p1"], np.zeros(n, np.int64)
    loop = jx.ClosedLoop(CFG, n, rng=rng, platform=platform)
    loop.set(theta)
    return loop.run(steps, record=("p1",))["p1"], loop.pulses


def same_noise(smoke: bool, res: dict) -> None:
    steps, n = (500, 3) if smoke else (20_000, 32)
    platforms = ("cpu",) if smoke else ("cpu", "gpu")
    seed, PD, res["cases"] = SEEDS["smoke" if smoke else "same-noise"], full_parkinsonian(), {}
    sets = random_settings(3 if smoke else N_SETTINGS)
    cases = {"healthy": (healthy(), None), "full_pd": (PD, None), "closed_loop": (PD, random_points(n, seed)), "settings": (sets, None)}
    for name, (p, theta) in cases.items():
        rng = lambda: np.random.default_rng(seed)
        if name == "settings":       # one reference run per setting, side by side in one JAX batch
            m = len(sets)
            runs = lambda ulp: np.concatenate([np_trace(q, None, [seed, i], steps, 1, ulp)[0] for i, q in enumerate(sets)], 1)
            want, pulses, kicked = runs(False), np.zeros(m, np.int64), runs(True)
            rng = lambda: jx.SplitRng([(np.random.default_rng([seed, i]), 1) for i in range(m)])
        else:
            m = n
            want, pulses = np_trace(p, theta, seed, steps, n, False)
            kicked, _ = np_trace(p, theta, seed, steps, n, True)
        floor = float(np.abs(kicked - want).max())
        res["cases"][name] = {}
        for pl in platforms:
            got, cnt = jx_trace(p, theta, rng(), steps, m, pl)
            v = lp.same_noise_verdict(float(np.abs(got - want).max()), floor)
            v.update(lanes=m, signal_sd=float(want.std(0).mean()), pulses=int(pulses.sum()), pulse_count_diff=int(np.abs(cnt - pulses).max()))
            v["pass"] = v["pass"] and v["pulse_count_diff"] == 0 and floor <= MAX_FLOOR
            res["cases"][name][pl] = v
        print(name, res["cases"][name], flush=True)
    res["verdict"] = "PASS" if all(v["pass"] for c in res["cases"].values() for v in c.values()) else "FAIL"


# ------------------------------------------------------------------ (b)
def _features(acc_db, pulses, x, n: int, avg_s: float) -> dict:
    out = {}
    for j, cond in enumerate(CONDITIONS):
        s = slice(j * n, (j + 1) * n)
        out[cond] = {"beta_db": acc_db[s], "mean_v": x[:, s].mean(0), "sd_v": x[:, s].std(0)}
        if cond != "off":
            out[cond]["pulses_per_s"] = pulses[s] / avg_s
    return out


def stats(smoke: bool, extension: bool, res: dict) -> None:
    seed = SEEDS["smoke" if smoke else "extension" if extension else "stats"]
    n = 3 if smoke else 1024 if extension else 256
    settle, avg, every = (500, 1000, 5) if smoke else (10_000, 50_000, 5)
    theta = np.repeat(np.array(list(CONDITIONS.values())), n, axis=0)
    avg_s, platform = avg * CFG.dt, "cpu" if smoke else "gpu"
    t0 = time.perf_counter()
    plant, stim = ref.make(CFG, len(theta), np.random.default_rng(seed))
    acc, x = np.zeros(len(theta)), np.empty((avg // every, len(theta)))
    for k in range(settle + avg):
        if k == settle:
            stim.reset_counts()
        dv, p = stim.step(plant.lfp(), *theta.T)
        plant.step(dv)
        if k >= settle:
            acc += p
            if (k - settle + 1) % every == 0:
                x[(k - settle) // every] = plant.lfp()
    raw = {"numpy": _features(power_db(acc / avg), stim.pulses, x, n, avg_s)}
    print(f"numpy: ran in {time.perf_counter() - t0:.0f} s", flush=True)
    for side, dtype in (("jax_f64", "float64"), ("jax_f32", "float32")):
        t0 = time.perf_counter()
        loop = jx.ClosedLoop(CFG, len(theta), seeds=jx.lane_seeds((seed,), len(theta)), dtype=dtype, platform=platform)
        loop.set(theta)
        loop.run(settle)
        before = loop.pulses
        loop.set(theta)
        x = loop.run(avg, record=("p1",), record_every=every)["p1"].astype(float)
        raw[side] = _features(power_db(np.asarray(loop.state["acc"]) / avg), loop.pulses - before, x, n, avg_s)
        print(f"{side}: ran in {time.perf_counter() - t0:.0f} s", flush=True)
    res["raw"] = raw
    res["judged"] = {s: lp.judge(raw["numpy"], raw[s], margin) for s in ("jax_f64", "jax_f32")}
    res["verdict"] = {s: j["verdict"] for s, j in res["judged"].items()}
    for s, j in res["judged"].items():
        lp.print_judgment(s, j)


def margin(metric: str, ref_mean: float) -> float:
    return {"beta_db": 0.2, "mean_v": 0.05, "sd_v": 0.02 * abs(ref_mean), "pulses_per_s": max(0.02 * abs(ref_mean), 0.1)}[metric]


# ------------------------------------------------------------------ (c)
def speed(smoke: bool, res: dict) -> None:
    sim_s = 0.2 if smoke else 5.0
    steps = round(sim_s / CFG.dt)

    def make_np(B):
        th = random_points(B, 0)
        plant, stim = ref.make(CFG, B, np.random.default_rng(0))
        return lambda: ref.run_block(plant, stim, th, 0, steps)

    def make_jax(dtype, platform):
        def make(B):
            loop, th = jx.ClosedLoop(CFG, B, seeds=jx.lane_seeds((0,), B), dtype=dtype, platform=platform), random_points(B, 0)
            return lambda: loop.run_block(th, 0, steps)
        return make

    cases = {"numpy": (make_np, [64] if smoke else [64, 1024, 4096]), "jax_cpu_f64": (make_jax("float64", "cpu"), [64] if smoke else [1024])}
    if not smoke:
        big = [1024, 16384, 65536, 262144]
        cases.update(jax_gpu_f64=(make_jax("float64", "gpu"), big), jax_gpu_f32=(make_jax("float32", "gpu"), big))
    res["rows"] = lp.speed(cases, sim_s, lambda rows: None)


def main() -> None:
    a = lp.parser(__doc__).parse_args()
    if a.extension and a.part != "stats":
        sys.exit("--extension belongs to stats")
    name = ("smoke_" if a.smoke else "") + a.part + ("_extension" if a.extension else "")
    t0 = time.perf_counter()
    res: dict = {"part": a.part, "smoke": lp.SMOKE_NOTE if a.smoke else False, "meta": lp.meta(sys.argv[1:]), "config": CFG.to_dict()}
    if a.smoke:
        print(lp.SMOKE_NOTE)
    if a.part == "same-noise":
        same_noise(a.smoke, res)
    elif a.part == "stats":
        stats(a.smoke, a.extension, res)
    else:
        speed(a.smoke, res)
    res["wall_s"] = time.perf_counter() - t0
    print(res.get("verdict", ""), lp.save(PLANT, name, res), f"({res['wall_s']:.0f} s)")


if __name__ == "__main__":
    main()
