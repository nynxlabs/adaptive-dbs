"""pawtrace panel entries for Mirkhani et al. 2025 (`fn(config, seed) -> series`).

mirkhani-fits       the 39 printed fits without stimulation: how synchronized are they? (Fig. 6C)
mirkhani-blocks     phase-locked blocks on each rat's best fit: ARC, PRC, and the effect's
                    dependence on amplitude, per pulse (Fig. 3B, 6I); per block (Fig. 6G) only the
                    larger strengthening is scored, not the slope against the amplitude before
mirkhani-coupling   the same blocks while the coupling K takes the network from asynchronous to
                    almost fully synchronized (Fig. 5C)

We found no pulse size in the paper, so the stimulation panels run a fixed list of sizes and report
every check at every size. "Amplitude" is the synchrony rho. Our choices are listed in
plants/parkinsons/mirkhani2025/README.md.

Each check is written as a number that is 0 on average when pulses do nothing and positive when our
model does what the paper describes, with a 95% interval: over the 13 rats in mirkhani-blocks, over
blocks in mirkhani-coupling. A check passes at a size when the whole interval is above 0
(`<check>_lo_<size>`). The pooled correlation R is reported as itself, with `_hi_` as the bound that
matters.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import welch
from scipy.stats import spearmanr
from scipy.stats import t as student_t

from controllers.parkinsons.mirkhani2025 import PhaseTrigger, wrap
from plants.parkinsons.mirkhani2025 import (
    FITS,
    SUBJECTS,
    KuramotoNetwork,
    Params,
    asynchronous_rho,
    best_fits,
)

PHASES = np.arange(8) * np.pi / 4          # eight equally spaced targets (Methods, "ECoG recording")
AMPLIFY, SUPPRESS = 0, 4                   # the phases the paper predicts for the two extremes: 0 and pi


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _curve(x, y) -> dict:
    return {"x": [float(v) for v in x], "y": [float(v) for v in y], "kind": "curve"}


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


# ---------------------------------------------------------------- simulation


def _run_chunk(job) -> dict[str, np.ndarray]:
    """One chunk of independent lanes: settle, stimulation off, stimulation on.

    Returns the traces' summaries per lane (rho_off, rho_on, pulses, prc) and the pre- and
    post-pulse amplitude of every pulse (pre, post, lane)."""
    params, targets, sizes, seed_key, settle_s, off_s, on_s, window_s = job
    net = KuramotoNetwork(params, np.random.SeedSequence(seed_key))
    dt = net.dt
    n_settle, n_off, n_on = (round(s / dt) for s in (settle_s, off_s, on_s))
    for _ in range(n_settle):
        net.step()
    trigger = PhaseTrigger(targets, [p.cycle_s for p in params])
    r = np.empty((n_off + n_on + 1, net.lanes), complex)
    fired = np.zeros((n_off + n_on, net.lanes), bool)
    r[0] = net.order
    for k in range(n_off + n_on):
        if k >= n_off:
            fired[k] = trigger(k * dt, np.angle(net.order))
            r[k + 1] = net.step(np.where(fired[k], sizes, 0.0))
        else:
            r[k + 1] = net.step()
    return summarize(r, fired, n_off, dt, round(window_s / dt))


def summarize(r: np.ndarray, fired: np.ndarray, n_off: int, dt: float, w: int) -> dict[str, np.ndarray]:
    """Eq. 6 and 7 and the pulse-based amplitude change, from order-parameter traces.

    `r` has one more sample than `fired`; a pulse at step k acts between r[k] and r[k + 1].
    prc: actual minus expected phase per pulse, so an advance is positive (our choice,
    README.md). `w`: samples averaged before and after each pulse."""
    rho = np.abs(r)
    psi = np.angle(r[0]) + np.vstack([np.zeros(r.shape[1]), np.cumsum(wrap(np.diff(np.angle(r), axis=0)), 0)])
    t = np.arange(len(r)) * dt
    to, yo = t[:n_off + 1], psi[:n_off + 1]
    tc = to - to.mean()
    slope = (tc[:, None] * yo).sum(0) / (tc**2).sum()
    expected = yo.mean(0) + slope * (t[-1] - to.mean())
    count = fired.sum(0)
    k, lane = np.nonzero(fired)
    ok = (k + 1 - w >= 0) & (k + 1 + w <= len(r))
    k, lane = k[ok], lane[ok]
    cs = np.vstack([np.zeros(r.shape[1]), np.cumsum(rho, 0)])
    return {
        "rho_off": rho[1:n_off + 1].mean(0), "rho_on": rho[n_off + 1:].mean(0), "pulses": count,
        "prc": (psi[-1] - expected) / np.maximum(count, 1),
        "pre": (cs[k + 1, lane] - cs[k + 1 - w, lane]) / w,
        "post": (cs[k + 1 + w, lane] - cs[k + 1, lane]) / w, "lane": lane,
    }


def run_blocks(params: list[Params], targets, sizes, seed: int, config: dict) -> dict[str, np.ndarray]:
    """Simulate one block per entry, in chunks of `chunk` lanes. The chunk size and the order of
    entries set the random streams; `workers` doesn't change the result."""
    c = int(config["chunk"])
    targets, sizes = np.asarray(targets, float), np.asarray(sizes, float)
    jobs = [(params[i:i + c], targets[i:i + c], sizes[i:i + c], (seed, j), config["settle_s"],
             config["off_s"], config["on_s"], config["pulse_window_s"])
            for j, i in enumerate(range(0, len(params), c))]
    out: list[dict] = []
    t0 = time.time()

    def collect(results):
        for res in results:
            out.append(res)
            _log(f"chunk {len(out)}/{len(jobs)} after {time.time() - t0:.0f} s")

    if int(config.get("workers", 1)) > 1:
        with ProcessPoolExecutor(int(config["workers"])) as pool:
            collect(pool.map(_run_chunk, jobs))
    else:
        collect(map(_run_chunk, jobs))
    for j, res in enumerate(out):
        res["lane"] = res["lane"] + j * c
    return {k: np.concatenate([res[k] for res in out]) for k in out[0]}


# ---------------------------------------------------------------- mirkhani-fits


def fits(config: dict, seed: int) -> dict:
    """Mean synchrony of the printed parameter sets, no stimulation."""
    reps, dt = int(config["realizations"]), 0.0005
    par = [f.params(noise=config["noise"]) for f in FITS for _ in range(reps)]
    n_settle, n = round(config["settle_s"] / dt), round(config["record_s"] / dt)
    rho, peak = np.empty(len(par)), np.empty(len(par))
    for j, i in enumerate(range(0, len(par), int(config["chunk"]))):
        net = KuramotoNetwork(par[i:i + int(config["chunk"])], np.random.SeedSequence((seed, j)))
        for _ in range(n_settle):
            net.step()
        r = np.empty((n, net.lanes), complex)
        for k in range(n):
            r[k] = net.step()
        rho[i:i + net.lanes] = np.abs(r).mean(0)
        f, S = welch(r.real, fs=1 / dt, nperseg=round(1 / dt), axis=0)      # as in Methods, "Model fitting": 1 s windows, 50%
        peak[i:i + net.lanes] = f[S.argmax(0)]
        _log(f"{i + net.lanes}/{len(par)} runs")
    rho, peak = rho.reshape(len(FITS), reps).mean(1), peak.reshape(len(FITS), reps).mean(1)
    floor = asynchronous_rho(par[0].n)
    by_rat = {s: rho[[i for i, f in enumerate(FITS) if f.subject == s]] for s in SUBJECTS}
    cv = np.array([v.std() / v.mean() for v in by_rat.values()])
    feats = {
        "asynchronous_rho": floor, "rho_min": rho.min(), "rho_max": rho.max(),
        "rho_max_over_floor": rho.max() / floor, "cv_max": cv.max(), "cv_median": np.median(cv),
        "peak_minus_omega0_max_hz": np.abs(peak - [f.omega0 / (2 * np.pi) for f in FITS]).max(),
        "excess_percent_median": 100 * (np.median(rho) / floor - 1),
        "spearman_rho_vs_printed_deviation": spearmanr(rho, [f.deviation for f in FITS]).statistic,
    }
    idx = range(len(FITS))
    return {"features": _table(feats), "rho_by_fit": _curve(idx, rho),
            "printed_deviation": _curve(idx, [f.deviation for f in FITS])}


# ---------------------------------------------------------------- measures shared by the block panels


def central_difference(y: np.ndarray, step: float) -> np.ndarray:
    """Central difference around the circle (last axis)."""
    return (np.roll(y, -1, -1) - np.roll(y, 1, -1)) / (2 * step)


def mean_interval(x: np.ndarray) -> tuple[float, float, float]:
    """(lower, mean, upper): 95% t interval of the mean of independent values."""
    return contrast([(1.0, x)])


def contrast(terms: list[tuple[float, np.ndarray]]) -> tuple[float, float, float]:
    """(lower, estimate, upper): 95% Welch interval of sum(c * mean(x)) over independent samples."""
    est = sum(c * x.mean() for c, x in terms)
    v = np.array([c * c * x.var(ddof=1) / len(x) for c, x in terms])
    if v.sum() == 0:
        return float(est), float(est), float(est)
    df = v.sum() ** 2 / sum(vi**2 / (len(x) - 1) for vi, (_, x) in zip(v, terms, strict=True))
    half = student_t.ppf(0.975, df) * np.sqrt(v.sum())
    return float(est - half), float(est), float(est + half)


def pooled_r_interval(x: np.ndarray, y: np.ndarray, draws: int = 2000) -> tuple[float, float, float]:
    """(lower, estimate, upper) of the correlation pooled over rats (rows) and phases (columns);
    95% percentile interval from resampling whole rats (fixed random stream)."""
    def r(a, b):
        a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
        return (a * b).sum(-1) / np.sqrt((a**2).sum(-1) * (b**2).sum(-1))

    i = np.random.default_rng(0).integers(0, len(x), (draws, len(x)))
    lo, hi = np.quantile(r(x[i].reshape(draws, -1), y[i].reshape(draws, -1)), [0.025, 0.975])
    return float(lo), float(r(x.ravel(), y.ravel())), float(hi)


def binned_effect(pre, change, ref_pre, ref_change, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean change minus the reference's, in `bins` equal-count bins of the reference's pre-pulse
    amplitude. Returns (bin centres, effect); a bin without pulses gives nan."""
    edges = np.quantile(ref_pre, np.linspace(0, 1, bins + 1))

    def means(x, y):
        i = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
        n = np.bincount(i, minlength=bins)
        with np.errstate(invalid="ignore"):
            return np.bincount(i, y, minlength=bins) / np.where(n > 0, n, np.nan)

    return means(ref_pre, ref_pre), means(pre, change) - means(ref_pre, ref_change)


# ---------------------------------------------------------------- mirkhani-blocks


def put(feats: dict, name: str, size: float, interval: tuple[float, float, float]) -> None:
    for k, v in zip(("lo", "est", "hi"), interval, strict=True):
        feats[f"{name}_{k}_{size:g}"] = v


def score_blocks(change, prc, pulses, sizes, bins: int) -> tuple[dict, dict]:
    """The checks of mirkhani-blocks, per pulse size.

    change, prc: (rats, conditions, blocks); condition 0 is the reference, then eight phases per
    size. pulses[rat][condition]: (pre-pulse amplitude, change) of every pulse."""
    ref = change[:, 0].mean(1)
    arc_all, prc_all = change.mean(2), prc.mean(2)
    feats, curves = {}, {}
    for i, a in enumerate(sizes):
        c = slice(1 + 8 * i, 9 + 8 * i)
        arc, p = arc_all[:, c], prc_all[:, c]
        # extremes: the curve's first harmonic peaks within 45 degrees of phase 0 (and so bottoms
        # within 45 degrees of pi) exactly when cosine part + sine part and cosine part - sine part are both > 0
        co, si = arc @ np.cos(PHASES) / 4, arc @ np.sin(PHASES) / 4
        put(feats, "extremes", a, min(mean_interval(co + si), mean_interval(co - si), key=lambda q: q[0]))
        feats[f"peak_phase_deg_{a:g}"] = np.degrees(np.arctan2(si.mean(), co.mean()))
        # R: the amplitude curve against the slope of the phase curve
        put(feats, "R", a, pooled_r_interval(arc, central_difference(p, np.pi / 4)))
        # asymmetry: amplification at 0 minus suppression at pi, both against the reference
        put(feats, "asymmetry", a, mean_interval(arc[:, AMPLIFY] + arc[:, SUPPRESS] - 2 * ref))
        # dip: middle bins minus lowest bin, in the direction of the effect, rat by rat
        for name, k, sign in (("dip_amplify", AMPLIFY, 1), ("dip_suppress", SUPPRESS, -1)):
            eff = np.array([sign * binned_effect(*pulses[j][1 + 8 * i + k], *pulses[j][0], bins)[1]
                            for j in range(len(arc))])
            put(feats, name, a, mean_interval(np.nanmean(eff[:, bins // 3: 2 * bins // 3], 1) - eff[:, 0]))
            curves[f"pulse_effect_{name[4:]}_{a:g}"] = _curve(np.arange(bins), eff.mean(0))
        curves[f"arc_{a:g}"], curves[f"prc_{a:g}"] = _curve(PHASES, arc.mean(0)), _curve(PHASES, p.mean(0))
    return feats, curves


def blocks(config: dict, seed: int) -> dict:
    """Block-based ARC and PRC, and amplitude dependence, on the best fit of each rat."""
    rats = [f.params(noise=config["noise"]) for f in best_fits()][: int(config.get("rats", 13))]
    A, reps = [float(a) for a in config["pulse_sizes_rad"]], int(config["blocks"])
    # condition 0 is the reference: the trigger runs (target 0) but the pulses have size 0
    cond = [(0.0, 0.0)] + [(ph, a) for a in A for ph in PHASES]
    entries = [(p, ph, a) for p in rats for ph, a in cond for _ in range(reps)]
    d = run_blocks([e[0] for e in entries], [e[1] for e in entries], [e[2] for e in entries], seed, config)
    shape = (len(rats), len(cond), reps)
    off, change = d["rho_off"].reshape(shape), (d["rho_on"] - d["rho_off"]).reshape(shape)
    # pulses are stored chunk by chunk, in time order: sort them by lane, then cut at each condition
    order = np.argsort(d["lane"], kind="stable")
    cut = np.searchsorted(d["lane"][order], np.arange(1, len(rats) * len(cond)) * reps)
    pre, dp = (np.split(v[order], cut) for v in (d["pre"], d["post"] - d["pre"]))
    pulses = [[(pre[j * len(cond) + k], dp[j * len(cond) + k]) for k in range(len(cond))] for j in range(len(rats))]
    scores, curves = score_blocks(change, d["prc"].reshape(shape), pulses, A, int(config["bins"]))
    feats = {"ref_slope": np.polyfit(off[:, 0].ravel(), change[:, 0].ravel(), 1)[0],
             "ref_change_mean": change[:, 0].mean(), "rho_off_mean": off.mean(),
             "pulse_rate_hz": d["pulses"].mean() / config["on_s"], **scores}
    return {"features": _table(feats), **curves}


# ---------------------------------------------------------------- mirkhani-coupling


def median_params(noise: str = "wiener") -> Params:
    """Ours: omega0, gamma and sigma at the median of the 39 printed fits."""
    return Params(omega0=float(np.median([f.omega0 for f in FITS])), gamma=float(np.median([f.gamma for f in FITS])),
                  sigma=float(np.median([f.sigma for f in FITS])), K=0.0, noise=noise)


MIDDLE = (0.9, 1.0, 1.1)     # K / critical K standing for "intermediate coupling" (ours)


def score_coupling(change, ks, sizes) -> dict:
    """The checks of mirkhani-coupling, per pulse size. change: (couplings, conditions, blocks);
    condition 0 is the reference, then the amplifying and the suppressing phase per size."""
    mid = [ks.index(k) for k in MIDDLE]
    feats: dict = {}
    for i, a in enumerate(sizes):
        amp, sup = 1 + 2 * i, 2 + 2 * i

        def limited(k: int, end: int, sign: int, middle=mid):
            """Half the middle effect minus the effect at an end; each effect is against the reference."""
            terms = [(sign * 0.5 / len(middle) * s, change[m, c]) for m in middle for s, c in ((1, k), (-1, 0))]
            return contrast(terms + [(-sign, change[end, k]), (sign, change[end, 0])])

        put(feats, "suppress_low_end", a, limited(sup, 0, -1))
        put(feats, "suppress_high_end", a, limited(sup, -1, -1))
        put(feats, "amplify_high_end", a, limited(amp, -1, 1))
        put(feats, "low_end_asymmetry", a, contrast([(1, change[0, amp]), (1, change[0, sup]), (-2, change[0, 0])]))
    return feats


def coupling(config: dict, seed: int) -> dict:
    """Change in synchrony per block against the synchrony before it, over a sweep of K."""
    base = median_params(config["noise"])
    ks = [float(k) for k in config["K_over_critical"]]
    A, reps = [float(a) for a in config["pulse_sizes_rad"]], int(config["blocks"])
    cond = [(0.0, 0.0)] + [(PHASES[k], a) for a in A for k in (AMPLIFY, SUPPRESS)]
    entries = [(base.with_(K=k * base.K_critical), ph, a) for k in ks for ph, a in cond for _ in range(reps)]
    d = run_blocks([e[0] for e in entries], [e[1] for e in entries], [e[2] for e in entries], seed, config)
    shape = (len(ks), len(cond), reps)
    blocks_ = (d["rho_on"] - d["rho_off"]).reshape(shape)
    change = blocks_.mean(2)
    rho = d["rho_off"].reshape(shape).mean((1, 2))
    feats = {"K_critical": base.K_critical, "rho_lowest": rho[0], "rho_highest": rho[-1],
             **score_coupling(blocks_, ks, A)}
    out = {"rho_vs_K": _curve(ks, rho), "reference": _curve(rho, change[:, 0])}
    for i, a in enumerate(A):
        out[f"amplify_{a:g}"] = _curve(rho, change[:, 1 + 2 * i] - change[:, 0])
        out[f"suppress_{a:g}"] = _curve(rho, change[:, 0] - change[:, 2 + 2 * i])
    return {"features": _table(feats), **out}
