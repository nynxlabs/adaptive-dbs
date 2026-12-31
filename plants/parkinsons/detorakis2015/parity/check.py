"""The parity and speed runs pre-registered in ../PARITY.md, JAX against the NumPy reference.

    python -m plants.parkinsons.detorakis2015.parity.check same-noise | stats | speed [--smoke]

Results go to runs/detorakis2015_parity/ (gitignored). Don't change a constant here after a run.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from controllers.parkinsons.detorakis2015.field_proportional import FieldProportional
from plants import light_parity as lp
from plants.parkinsons.detorakis2015 import Params, STNGPeField
from plants.parkinsons.detorakis2015.jaxfield import STNGPeFieldJax

from .common import proportional

PLANT = "detorakis2015"
P = Params()
SLOW = Params(c1=P.c1 * 0.65, c2=P.c2 * 0.65)   # the slow-axon corner of protocol A
# condition: (params, controller settings or None); on from 500 ms, as in the paper's protocols
CONDITIONS = {
    "open": (P, None),
    "open_slow": (SLOW, None),
    "kc2": (P, dict(kc=2.0)),
    "single_kc6.5": (P, dict(kc=6.5, mode="single")),
    "kc6_T7": (P, dict(kc=6.0, delay_steps=7)),
}
TF_MS, ON_MS, AMP_MS, FREQ_MS = 1000.0, 500.0, 600.0, 500.0   # windows run to the end
LANES = {"stats": 64, "extension": 192, "same-noise": 8, "smoke": 3}
SEED = {"stats": 5000, "extension": 5001, "same-noise": 5002, "smoke": 1000}
SETTINGS_SEED, N_SETTINGS, SPREAD = 5600, 32, 0.35            # protocol A's five parameters and range


def reference(p: Params, ctrl: dict | None, lanes: int, seed: int, steps: int, ulp: bool = False) -> np.ndarray:
    """The NumPy reference: every node, (steps, 2, lanes, n)."""
    m = STNGPeField(p, lanes=lanes, seed=seed)
    c = FieldProportional(**ctrl) if ctrl else None
    kick = np.random.default_rng(0)
    z = np.empty((steps, 2, lanes, m.n))
    for k in range(steps):
        u = c(m.z1) if c else None
        m.step(u if k >= ON_MS / p.dt else None)
        if ulp:
            lp.nudge(m.h1[m.ptr], kick)
            lp.nudge(m.h2[m.ptr], kick)
        z[k] = m.z1, m.z2
    return z


def jax_run(params, ctrl, lanes, seed, steps, *, rng, record="nodes", dtype="float64", platform="cpu") -> np.ndarray:
    m = STNGPeFieldJax(params, lanes, seed, rng=rng, dtype=dtype, platform=platform)
    law, s0 = proportional(lanes=lanes, on_step=round(ON_MS / P.dt), dtype=dtype, **ctrl) if ctrl else (None, None)
    r = m.run(steps, control=law, control_state=s0, record=record)
    return np.stack([r["z1"], r["z2"]], 1).astype(float)


def random_settings() -> list[Params]:
    """32 settings: K12, K21, K22, c1 and c2 scaled by independent uniform factors in 1 +- 0.35."""
    rng = np.random.default_rng(SETTINGS_SEED)
    return [P.with_(**{k: getattr(P, k) * rng.uniform(1 - SPREAD, 1 + SPREAD) for k in ("K12", "K21", "K22", "c1", "c2")})
            for _ in range(N_SETTINGS)]


def same_noise(smoke: bool, res: dict) -> None:
    key = "smoke" if smoke else "same-noise"
    lanes, seed = LANES[key], SEED[key]
    steps = 600 if smoke else round(TF_MS / P.dt)
    platforms = ("cpu",) if smoke else ("cpu", "gpu")
    res["cases"] = {}

    def score(name, ref, ulp, jx):
        floor = float(np.abs(ulp - ref).max())
        res["cases"][name] = {pl: lp.same_noise_verdict(float(np.abs(j - ref).max()), floor) for pl, j in jx.items()}
        print(name, res["cases"][name], flush=True)

    for name, (p, ctrl) in CONDITIONS.items():
        score(name, reference(p, ctrl, lanes, seed, steps), reference(p, ctrl, lanes, seed, steps, ulp=True),
              {pl: jax_run(p, ctrl, lanes, seed, steps, rng="numpy", platform=pl) for pl in platforms})
    ps = random_settings()[:3 if smoke else N_SETTINGS]
    seeds = [seed + 10 + i for i in range(len(ps))]
    ref, ulp = (np.concatenate([reference(p, None, 1, s, steps, ulp=u) for p, s in zip(ps, seeds)], 2) for u in (False, True))
    score("settings", ref, ulp, {pl: jax_run(ps, None, len(ps), seeds, steps, rng="numpy", platform=pl) for pl in platforms})
    res["verdict"] = "PASS" if all(v["pass"] for c in res["cases"].values() for v in c.values()) else "FAIL"


def features(z: np.ndarray, cond: str) -> dict[str, np.ndarray]:
    """Per lane, from the spatial means (steps, 2, lanes): mean and half peak-to-peak over [600, 1000)
    ms, and without stimulation the main harmonic over [500, 1000) ms (the panels' rules)."""
    w = z[round(AMP_MS / P.dt):]
    out = {}
    for i, pop in enumerate(("stn", "gpe")):
        out[f"mean_{pop}"] = w[:, i].mean(0)
        out[f"halfpp_{pop}"] = 0.5 * np.ptp(w[:, i], axis=0)
        if CONDITIONS[cond][1] is None:
            s = z[round(FREQ_MS / P.dt):, i]
            F = np.abs(np.fft.rfft(s - s.mean(0), n=8192, axis=0))
            out[f"hz_{pop}"] = np.fft.rfftfreq(8192, P.dt / 1000.0)[np.argmax(F, axis=0)]
    return out


def margin(metric: str, ref_mean: float) -> float:
    if metric.startswith("hz"):
        return 0.25
    return max((0.02 if metric.startswith("mean") else 0.05) * abs(ref_mean), 0.5)


def stats(smoke: bool, extension: bool, res: dict) -> None:
    key = "smoke" if smoke else "extension" if extension else "stats"
    lanes, seed, steps = LANES[key], SEED[key], round(TF_MS / P.dt)
    sides = {"jax_f64": ("float64", "cpu" if smoke else "gpu"), "jax_f32": ("float32", "cpu" if smoke else "gpu")}
    raw: dict = {s: {} for s in ("numpy", *sides)}
    for cond, (p, ctrl) in CONDITIONS.items():
        raw["numpy"][cond] = features(reference(p, ctrl, lanes, seed, steps).mean(-1), cond)
        for side, (dtype, pl) in sides.items():
            raw[side][cond] = features(jax_run(p, ctrl, lanes, seed, steps, rng="jax", record="mean", dtype=dtype, platform=pl), cond)
        print(f"{cond}: ran", flush=True)
    res["raw"] = raw
    res["judged"] = {s: lp.judge(raw["numpy"], raw[s], margin) for s in sides}
    for s, j in res["judged"].items():
        lp.print_judgment(s, j)


def speed(smoke: bool, res: dict) -> None:
    sim_s = 0.05 if smoke else 1.0
    steps = round(sim_s * 1000 / P.dt)
    small, big = ([1, 64], [1, 64]) if smoke else ([1, 16, 256, 4096], [1, 16, 256, 4096, 65536])

    def make_np(B):
        def go():
            m = STNGPeField(P, lanes=B, seed=0)
            for _ in range(steps):
                m.step()
        return go

    def make_jax(dtype, platform, mixed):
        def make(B):
            sets = random_settings()
            ps = [sets[i % N_SETTINGS] for i in range(B)] if mixed else P
            m = STNGPeFieldJax(ps, B, list(range(B)) if mixed else 0, rng="jax", dtype=dtype, platform=platform)

            def go():
                m.run(steps)
            return go
        return make

    cases = {"numpy": (make_np, small), "jax_cpu_f64": (make_jax("float64", "cpu", False), small)}
    if smoke:
        cases["jax_cpu_f64_mixed"] = (make_jax("float64", "cpu", True), small)
    else:
        cases["jax_gpu_f64"] = (make_jax("float64", "gpu", False), big)
        cases["jax_gpu_f64_mixed"] = (make_jax("float64", "gpu", True), big)
        cases["jax_gpu_f32_mixed"] = (make_jax("float32", "gpu", True), big)
    res["rows"] = lp.speed(cases, sim_s, lambda rows: None)


def main() -> None:
    a = lp.parser(__doc__).parse_args()
    if a.extension and a.part != "stats":
        sys.exit("--extension belongs to stats")
    name = ("smoke_" if a.smoke else "") + a.part + ("_extension" if a.extension else "")
    t0 = time.perf_counter()
    res: dict = {"part": a.part, "smoke": lp.SMOKE_NOTE if a.smoke else False, "meta": lp.meta(sys.argv[1:])}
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
