"""The parity and speed runs pre-registered in ../PARITY.md, JAX against the NumPy reference.

    python -m plants.parkinsons.holgado2010.parity.check same-noise | stats | speed [--smoke]

Results go to runs/holgado2010_parity/ (gitignored). Don't change a constant here after a run.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from plants import light_parity as lp
from plants.parkinsons.holgado2010 import Params, STNGPeRate
from plants.parkinsons.holgado2010.jaxrate import STNGPeRateJax

PLANT = "holgado2010"
U2 = 60.0 / 139.4
STEP_MS = 500.0
FB_GAIN = 0.1            # u1 = -0.1 x1: a toy law of ours, only to exercise the control hook
MINUS = Params(u2_sign=-1.0)   # the minus sign, as Fleming et al. (2020) print it (README.md)
# condition: (params, cortical input after 500 ms, 50 Hz striatal tone, feedback)
CONDITIONS = {
    "p27": (MINUS, 27.0, False, False),
    "p42": (MINUS, 42.0, False, False),
    "p80_tone": (MINUS, 80.0, True, False),
    "p80_tone_fb": (MINUS, 80.0, True, True),
    "p80_tone_plus": (Params(), 80.0, True, False),
}
NOISE_SD = (1.0, 1.0)
TF_MS, T0_MS, EVERY = 5000.0, 1000.0, 10     # analysed: [1, 5) s, sampled every 1 ms
SEEDS = {"stats": range(5000, 5064), "extension": range(5200, 5392), "same-noise": range(5500, 5508),
         "smoke": range(1000, 1003)}
SETTINGS_SEED, N_SETTINGS, SPREAD = 5600, 32, 0.35
VARIED = ("c12", "c21", "c22", "g1", "g2", "tau1", "tau2")


def _law(state, x1, x2, k):
    return state, -FB_GAIN * x1


_drives: dict = {}


def drive_for(p_high: float, tone: bool):
    """The inputs as a JAX function, one object per condition so it compiles once."""
    import jax.numpy as jnp

    def drive(t):
        u2 = U2 + 2.0 * jnp.sin(2 * jnp.pi * 50.0 * t / 1000.0) if tone else U2
        return jnp.where(t <= STEP_MS, 27.0, p_high), u2
    return _drives.setdefault((p_high, tone), drive)


def reference(p: Params, p_high: float, tone: bool, fb: bool, seeds, steps: int, every: int, ulp: bool = False):
    """The NumPy reference, one lane per seed, each lane with its own default_rng(seed) noise."""
    m = STNGPeRate(p, lanes=len(seeds))
    gens = [np.random.default_rng(s) for s in seeds]
    kick = np.random.default_rng(0)
    x = np.empty((steps // every, 2, len(seeds)))
    z = None
    for k in range(steps):
        if k % 1000 == 0:
            z = np.stack([g.standard_normal((min(1000, steps - k), 2)) for g in gens], -1)
        t = k * p.dt
        tt = np.array([t, t + 0.5 * p.dt, t + p.dt])
        pin = np.where(tt <= STEP_MS, 27.0, p_high)
        u2 = U2 + 2.0 * np.sin(2 * np.pi * 50.0 * tt / 1000.0) if tone else np.full(3, U2)
        n1, n2 = z[k % 1000]
        x1, x2 = m.step(-FB_GAIN * m.x1 if fb else 0.0, pin[:, None] + NOISE_SD[0] * n1, u2[:, None] + NOISE_SD[1] * n2)
        if ulp:
            lp.nudge(x1, kick)
            lp.nudge(x2, kick)
            m.h1[m.k % m.hist_len], m.h2[m.k % m.hist_len] = x1, x2
        if (k + 1) % every == 0:
            x[k // every] = x1, x2
    return x


def jax_run(params, p_high, tone, fb, seeds, steps, every, *, rng, dtype="float64", platform="cpu"):
    m = STNGPeRateJax(params, None if isinstance(params, list) else len(seeds), dtype=dtype, platform=platform)
    r = m.run(steps, drive=drive_for(p_high, tone), control=_law if fb else None, noise_sd=NOISE_SD,
              seeds=list(seeds), rng=rng, record_every=every)
    return np.stack([r["x1"], r["x2"]], 1).astype(float)


def random_settings() -> list[Params]:
    """32 settings: seven parameters scaled by independent uniform factors in 1 +- 0.35, delays drawn
    from 1 to 10 ms in whole 0.1 ms steps, delay handling and history alternating."""
    rng = np.random.default_rng(SETTINGS_SEED)
    out = []
    for i in range(N_SETTINGS):
        kw = {k: getattr(MINUS, k) * rng.uniform(1 - SPREAD, 1 + SPREAD) for k in VARIED}
        kw.update({k: int(rng.integers(10, 101)) / 10.0 for k in ("d11", "d12", "d21", "d22")})
        out.append(MINUS.with_(**kw, delay_interp=("linear", "hold")[i % 2], history=("zero", "fixed_point")[i // 2 % 2]))
    return out


def same_noise(smoke: bool, res: dict) -> None:
    seeds = SEEDS["smoke"] if smoke else SEEDS["same-noise"]
    steps = 1000 if smoke else int(TF_MS / MINUS.dt)
    platforms = ("cpu",) if smoke else ("cpu", "gpu")
    settings = random_settings()[:3 if smoke else N_SETTINGS]
    cases = {c: ([v[0]] * len(seeds), list(seeds), v[1:]) for c, v in CONDITIONS.items()}
    cases["settings"] = (settings, [seeds[i % len(seeds)] for i in range(len(settings))], (80.0, True, False))
    res["cases"] = {}
    for name, (ps, ss, (ph, tone, fb)) in cases.items():
        groups = [(ps[0], ss, slice(None))] if name != "settings" else [(p, [s], slice(i, i + 1)) for i, (p, s) in enumerate(zip(ps, ss))]
        jx = {pl: jax_run(ps, ph, tone, fb, ss, steps, 1, rng="numpy", platform=pl) for pl in platforms}
        diff, floor = dict.fromkeys(platforms, 0.0), 0.0
        for p, s, lanes in groups:
            ref = reference(p, ph, tone, fb, s, steps, 1)
            floor = max(floor, float(np.abs(reference(p, ph, tone, fb, s, steps, 1, ulp=True) - ref).max()))
            for pl in platforms:
                diff[pl] = float(np.maximum(diff[pl], np.abs(jx[pl][:, :, lanes] - ref).max()))  # keeps a NaN
        res["cases"][name] = {pl: lp.same_noise_verdict(diff[pl], floor) for pl in platforms}
        print(name, res["cases"][name], flush=True)
    res["verdict"] = "PASS" if all(v["pass"] for c in res["cases"].values() for v in c.values()) else "FAIL"


def features(x: np.ndarray, cond: str) -> dict[str, np.ndarray]:
    """Per lane, from the 1 ms samples of [1, 5) s (shape (4000, 2, lanes))."""
    _, _, tone, _ = CONDITIONS[cond]
    s = x - x.mean(0)
    n = len(x)
    F = 2.0 * np.abs(np.fft.rfft(s[:, 0], axis=0)) / n          # amplitude per bin, bins of 1/T Hz
    f = np.fft.rfftfreq(n, EVERY * MINUS.dt / 1000.0)
    beta = (f >= 13.0) & (f <= 30.0)
    out = {"mean_x1": x[:, 0].mean(0), "mean_x2": x[:, 1].mean(0), "sd_x1": s[:, 0].std(0), "sd_x2": s[:, 1].std(0),
           "beta_rms_x1": np.sqrt(0.5 * (F[beta] ** 2).sum(0))}
    if tone:
        out["tone50_x1"] = F[np.argmin(np.abs(f - 50.0))]
    if cond == "p42":
        out["peak_hz_x1"] = f[beta][np.argmax(F[beta], axis=0)]
    return out


def margin(metric: str, ref_mean: float) -> float:
    if metric.startswith("mean"):
        return max(0.02 * abs(ref_mean), 0.2)
    if metric.startswith("peak_hz"):
        return 0.5
    return max(0.05 * abs(ref_mean), 0.2)


def stats(smoke: bool, extension: bool, res: dict) -> None:
    seeds = SEEDS["smoke" if smoke else "extension" if extension else "stats"]
    steps = int((1200.0 if smoke else TF_MS) / MINUS.dt)
    skip = int(T0_MS / MINUS.dt) // EVERY
    sides = {"jax_f64": ("float64", "cpu" if smoke else "gpu"), "jax_f32": ("float32", "cpu" if smoke else "gpu")}
    raw: dict = {s: {} for s in ("numpy", *sides)}
    for cond, (p, ph, tone, fb) in CONDITIONS.items():
        raw["numpy"][cond] = features(reference(p, ph, tone, fb, seeds, steps, EVERY)[skip:], cond)
        for side, (dtype, pl) in sides.items():
            raw[side][cond] = features(jax_run(p, ph, tone, fb, seeds, steps, EVERY, rng="jax", dtype=dtype, platform=pl)[skip:], cond)
        print(f"{cond}: ran", flush=True)
    res["raw"] = raw
    res["judged"] = {s: lp.judge(raw["numpy"], raw[s], margin) for s in sides}
    for s, j in res["judged"].items():
        lp.print_judgment(s, j)


def speed(smoke: bool, res: dict) -> None:
    sim_s = 0.05 if smoke else 1.0
    steps = round(sim_s * 1000 / MINUS.dt)
    small, big = ([1, 64], [1, 64]) if smoke else ([1, 16, 256, 4096], [1, 16, 256, 4096, 65536])

    def make_np(B):
        def go():
            m = STNGPeRate(MINUS, lanes=B)
            for _ in range(steps):
                m.step(0.0, 42.0, U2)
        return go

    def make_jax(dtype, platform, mixed):
        def make(B):
            sets = random_settings()
            ps = [sets[i % N_SETTINGS].with_(history="zero") for i in range(B)] if mixed else MINUS
            m = STNGPeRateJax(ps, B, dtype=dtype, platform=platform)

            def go():
                m.run(steps, p_in=42.0, u2=U2, record_every=EVERY)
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
