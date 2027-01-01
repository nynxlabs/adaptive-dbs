"""pawtrace panel entries for Kromer, Bokil & Tass 2023 (`fn(config, seed) -> series`).

tuning      the paper's own tuning runs, with eight mean firing rates to compare with (§2.1.3)
evoked      responses of the center STN and GPe cell to cortical pulses (Fig. 3)
blocks      the same with one input to the center cells cut (Fig. 4)
rates       spread of single-cell firing rates in N-, D- and S-networks (Fig. 6)
spatial     responses along the coordinate in the three networks (Fig. 5, 7)
two_site    how a priming pulse changes the response to a test pulse (Fig. 9, Eq. 13-14)

One panel seed fixes the network; trial j of a condition has its own noise. The paper's design is 40 s
without pulses, then 500 pulses 1.7 s apart, five trials for the center cell and 24 for the maps (§2.3).

We found no rule in the paper for its features of a response ("early excitation", "late inhibition").
`stn_features` and `gpe_features` are our rules, fixed before any run. Three other rules (`half_width`, `bump_z`
and the late-inhibition area in `blocks`) counted noise as signal in our first version. We fixed them on dec 25 2026,
after the first runs of `tuning` and `evoked` and before any panel that uses them ran. `rates`, `spatial` and
`two_site` haven't been run.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from plants.parkinsons.kromer2023 import Network, build_wiring
from plants.parkinsons.kromer2023.controlled import network_rngs, two_site
from plants.parkinsons.kromer2023.model import stim_profile
from plants.parkinsons.kromer2023.params import (G_MSN_GPE_TEXT, MU_SCALE, POISSON_GPE_HZ, POISSON_STN_HZ, SIGMA_S,
                                                 TUNING_TARGETS)

PRE_MS, POST_MS = 200, 700              # the stretch around a test pulse that is kept, 1 ms bins (§2.3)
AREA_WIDTH, T_MINUS, T_PLUS = 0.045, 190, 200           # A, T-, T+ (§3.6, Fig. 9 caption)
NETWORK_KEYS = ("msn_ramp", "u2_off", "dt_ms")


# ---------------------------------------------------------------- running

def _progress(done: int, total: int) -> None:
    """"done/total" to scruff's progress file, if this runs under scruff."""
    if path := os.environ.get("SCRUFF_PROGRESS"):
        Path(path).write_text(f"{done}/{total}\n")


def _map(fn, jobs: list, workers: int) -> list:
    out = []
    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        for x in pool.map(fn, jobs):
            out.append(x)
            _progress(len(out), len(jobs))
    return out


def _trial_seed(seed: int, *label: int) -> int:
    return int(np.random.SeedSequence([seed, *label]).generate_state(1)[0])


def _conductances(config: dict, n: int, table: bool = True) -> dict:
    """G_MSN,GPe for three connections: Table 3's, or for the tuning runs the one in their text (§2.1.3)."""
    source = config.get("g_msn_gpe", "table" if table else "text")
    return {"msn_gpe": G_MSN_GPE_TEXT} if source == "text" and n == 3 else {}


def make(config: dict, net_seed: int, trial_seed: int, *, kind: str = "N", n: int = 3, cuts: dict | None = None,
         conductances: dict | None = None, mu_scale: float = MU_SCALE, poisson: dict | None = None) -> Network:
    """`cuts`: {pathway: how many center cells lose that input}."""
    wire, cells, trial = network_rngs(net_seed, trial_seed)
    w = build_wiring(kind, n, wire, autapses=bool(config.get("autapses", False)))
    for path, m in (cuts or {}).items():
        w = w.cut(path, w.center(path.split("_")[1], m))
    return Network(w, n, cells, trial, mu_scale=mu_scale, poisson=poisson,
                   conductances=_conductances(config, n) if conductances is None else conductances,
                   **{k: config[k] for k in NETWORK_KEYS if k in config})


def mean_rates(net: Network, lead_ms: float, count_ms: float) -> dict[str, np.ndarray]:
    """Every STN and GPe cell's rate (Hz) over `count_ms` after `lead_ms`."""
    net.run(lead_ms)
    out = net.run(count_ms)
    return {p: np.bincount(out[p][1], minlength=len(net.C[p])) / count_ms * 1000.0 for p in ("stn", "gpe")}


def psth(net: Network, sites, *, lead_ms: float, n_pulses: int, period_ms: float, sigma: float = SIGMA_S) -> dict:
    """Spikes per pulse and 1 ms bin of every STN and GPe cell, from `PRE_MS` before to `POST_MS` after the
    last pulse of `sites` ((coordinate, lag in ms), ...). Bin b holds spikes at [b, b + 1) ms."""
    net.run(lead_ms)
    test = PRE_MS + max(lag for _, lag in sites)
    if test + POST_MS > period_ms:
        raise ValueError("the kept stretch runs into the next pulse")
    pulses = [(PRE_MS + lag, stim_profile(net.wiring.s["ctx"], s, sigma)) for s, lag in sorted(sites, key=lambda x: x[1])]
    hist = {p: np.zeros((len(net.C[p]), PRE_MS + POST_MS)) for p in ("stn", "gpe")}
    for _ in range(n_pulses):
        t0 = net.t_ms
        out = net.run(period_ms, pulses)
        for p, h in hist.items():
            b = np.floor(out[p][0] - t0 - test + 1e-6).astype(int) + PRE_MS
            ok = (b >= 0) & (b < h.shape[1])
            np.add.at(h, (out[p][1][ok], b[ok]), 1.0)
    return {p: h / n_pulses for p, h in hist.items()}


# ---------------------------------------------------------------- reading a response

def _smooth(y: np.ndarray, k: int = 3) -> np.ndarray:
    return np.convolve(y, np.ones(k) / k, mode="same")


def epochs(p: np.ndarray, base: float, se: float, z: float = 4.0, shortest: int = 3) -> list[tuple[int, int, int]]:
    """Stretches of at least `shortest` ms where the 3 ms mean of `p` (from the pulse on) is more than `z`
    standard errors from `base`: (sign, first bin, one past the last)."""
    s = np.where(p > base + z * se, 1, np.where(p < base - z * se, -1, 0))
    edges = np.flatnonzero(np.diff(np.concatenate([[9], s, [9]])))
    return [(int(s[a]), int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if s[a] != 0 and b - a >= shortest]


def response(hist: np.ndarray, n_events: int) -> dict:
    """A cell's response: smoothed curve from the pulse on, baseline (the 200 ms before it), and the
    standard error of a smoothed bin if spikes were independent."""
    base = float(hist[:PRE_MS].mean())
    y = _smooth(hist)[PRE_MS:PRE_MS + 400]
    return {"y": y, "base": base, "se": max(np.sqrt(base * (1 - base) / (3 * n_events)), 1e-12)}


def _peaks(r: dict) -> np.ndarray:
    """Peaks above baseline that also stand out from their surroundings, both by 4 standard errors."""
    p, _ = find_peaks(r["y"][:100], height=r["base"] + 4 * r["se"], prominence=4 * r["se"])
    return p


def stn_features(r: dict) -> dict[str, float]:
    """Early excitation: first peak. Late excitation: the highest later peak in 100 ms. Late inhibition: the longest
    stretch below baseline that starts after the late excitation. `sequence` is 1 if all three are there."""
    e, p = epochs(r["y"], r["base"], r["se"]), _peaks(r)
    up = [x for x in e if x[0] > 0]
    out = {"onset": float(up[0][1]) if up else np.nan, "sequence": 0.0, "early": np.nan, "late": np.nan,
           "t_early": np.nan, "t_late": np.nan, "inh_ms": 0.0, "inh_depth": 0.0, "late_exc_ms": np.nan,
           "t_inh": np.nan, "t_inh_end": np.nan}
    if len(p):
        out |= {"early": r["y"][p[0]] - r["base"], "t_early": float(p[0])}
    if len(p) > 1:
        q = p[1:][np.argmax(r["y"][p[1:]])]
        out |= {"late": r["y"][q] - r["base"], "t_late": float(q)}
        out["late_exc_ms"] = float(sum(b - a for s, a, b in e if s > 0 and a <= q < b))
        low = [(b - a, a, b) for s, a, b in e if s < 0 and a > q]
        if low:
            n, a, b = max(low)
            out |= {"inh_ms": float(n), "inh_depth": float(r["base"] - r["y"][a:b].mean()), "sequence": 1.0,
                    "t_inh": float(a), "t_inh_end": float(b)}
    return out


def gpe_features(r: dict) -> dict[str, float]:
    """Early excitation: first stretch above baseline. Inhibition: the first one below it after that. Late
    excitation: the first one above it after that."""
    e = epochs(r["y"], r["base"], r["se"])
    out = {"onset": np.nan, "sequence": 0.0, "early": np.nan, "inh_depth": 0.0, "late": np.nan, "t_early": np.nan,
           "t_inh": np.nan, "t_late": np.nan}
    want, found = 1, []
    for s, a, b in e:
        if s == want:
            found.append((s, a, b))
            want = -want
        if len(found) == 3:
            break
    for (s, a, b), name in zip(found, ("early", "inh_depth", "late")):
        k = a + int(np.argmax(s * (r["y"][a:b] - r["base"])))
        out[name] = s * (r["y"][k] - r["base"])
        out[{"early": "t_early", "inh_depth": "t_inh", "late": "t_late"}[name]] = float(k)
    if found:
        out["onset"] = float(found[0][1])
    out["sequence"] = float(len(found) == 3)
    return out


def window_change(r: dict, at: float, half: int = 2) -> float:
    """Mean change from the cell's own baseline within `half` ms of `at`."""
    if not np.isfinite(at):
        return np.nan
    a = max(int(at) - half, 0)
    return float(r["y"][a:int(at) + half + 1].mean() - r["base"])


def stretch_drop(r: dict, start: float, end: float) -> float:
    """Summed drop below the cell's own baseline over [start, end) ms. Rises count against it, so noise averages
    out to 0 instead of adding up."""
    if not (np.isfinite(start) and np.isfinite(end)):
        return np.nan
    return float((r["base"] - r["y"][int(start):int(end)]).sum())


def half_width(size: np.ndarray, s: np.ndarray) -> float:
    """Full width at half height (L) of the response around coordinate 0. `size` is averaged with a Gaussian of
    SD 0.01 L first; the height is the average at 0. The far tails don't enter."""
    grid = np.arange(-0.45, 0.4501, 0.001)
    k = np.exp(-0.5 * ((grid[:, None] - s[None]) / 0.01) ** 2)
    y = (k * size).sum(1) / k.sum(1)
    mid = int(np.argmin(np.abs(grid)))
    if y[mid] <= 0:
        return np.nan
    below = y < y[mid] / 2
    left, right = np.flatnonzero(below[:mid]), np.flatnonzero(below[mid:])
    if not len(left) or not len(right):
        return np.nan
    return float(grid[mid + right[0]] - grid[left[-1]])


def bump_z(at: float, neighbors: tuple[float, ...], noise: float, n_bins: int) -> float:
    """How far one L (Eq. 13-14) stands above its highest neighbor, in standard errors of that difference.

    With noise alone every bin's difference has variance v = noise / n_bins, where `noise` is the L of two
    independent sets of the same condition. An L then has variance 2 n v^2 + 4 v (L - n v), the second term
    only if L is above the noise."""
    v = noise / n_bins
    var = lambda x: 2 * n_bins * v ** 2 + 4 * v * max(x - noise, 0.0)  # noqa: E731
    top = max(neighbors)
    return float((at - top) / np.sqrt(var(at) + var(top)))


def modes(x: np.ndarray, width: float) -> int:
    """Peaks of a Gaussian-smoothed histogram (SD `width`) that stand out by a tenth of the highest."""
    grid = np.arange(-4 * width, x.max() + 4 * width + 1e-9, width / 10)
    h = np.histogram(x, bins=np.append(grid, grid[-1] + width / 10))[0].astype(float)
    kernel = np.exp(-0.5 * (np.arange(-40, 41) / 10) ** 2)
    d = np.convolve(h, kernel, mode="same")
    return len(find_peaks(d / d.max(), prominence=0.1)[0])


# ---------------------------------------------------------------- series

def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


def _curve(x, y) -> dict:
    return {"x": [float(v) for v in x], "y": [float(v) for v in y]}


def _center_responses(config: dict, seed: int, conditions: dict[str, dict]) -> dict[str, dict]:
    """{condition: {"stn"/"gpe": response of the center cell, averaged over trials}}."""
    m, pulses = int(config["n_trials"]), int(config["n_pulses"])
    jobs = [(c, j) for j in range(m) for c in conditions]

    def one(job):
        c, j = job
        net = make(config, seed, _trial_seed(seed, 1, list(conditions).index(c), j), **conditions[c])
        h = psth(net, ((0.0, 0.0),), lead_ms=config["lead_ms"], n_pulses=pulses, period_ms=config["period_ms"])
        return {p: h[p][net.wiring.center(p)[0]] for p in h}

    rows = dict(zip(jobs, _map(one, jobs, config.get("workers", 1))))
    return {c: {p: response(np.mean([rows[c, j][p] for j in range(m)], axis=0), m * pulses) for p in ("stn", "gpe")}
            for c in conditions}


def tuning(config: dict, seed: int) -> dict:
    """§2.1.3. Conductances before mu_scale, center third of the cells, one network per simulation. The last
    two rows are the network we use for the figures (Table 3 with mu_scale); we found no rates for it in the text."""
    text = _conductances(config, 3, table=False)
    none = {"gpe_gpe": 0.0, "msn_gpe": 0.0}
    cases = {"stn_alone": dict(conductances={"gpe_stn": 0.0}, mu_scale=1.0, poisson={"gpe": 0.0}),
             "stn_poisson_gpe": dict(conductances={}, mu_scale=1.0, poisson={"gpe": POISSON_GPE_HZ}),
             "gpe_no_gaba_3": dict(conductances=none, mu_scale=1.0, poisson={"stn": POISSON_STN_HZ}),
             "gpe_no_gaba_30": dict(n=30, conductances=none, mu_scale=1.0, poisson={"stn": POISSON_STN_HZ}),
             "full_3": dict(conductances=text, mu_scale=1.0), "full_30": dict(n=30, conductances={}, mu_scale=1.0),
             "used_3": dict(n=3), "used_30": dict(n=30)}
    m = int(config["n_sims"])
    jobs = [(c, j) for j in range(m) for c in cases]

    def one(job):
        c, j = job
        s = _trial_seed(seed, 0, j)
        net = make(config, s, s, **cases[c])
        x = mean_rates(net, config["lead_ms"], config["count_ms"])
        return {p: x[p][net.wiring.center(p, len(x[p]) // 3)].mean() for p in x}

    rows = dict(zip(jobs, _map(one, jobs, config.get("workers", 1))))
    vals = {}
    for c in cases:
        pops = {"stn": "stn", "gpe": "gpe"}[c[:3]] if c[:3] in ("stn", "gpe") else None
        for p in ([pops] if pops else ["stn", "gpe"]):
            vals[c if pops else f"{c}_{p}"] = np.array([rows[c, j][p] for j in range(m)])
    return {"features": _table({k: v.mean() for k, v in vals.items()}),
            "se": _table({k: v.std(ddof=1) / np.sqrt(m) if m > 1 else 0.0 for k, v in vals.items()}),
            "printed": _table(TUNING_TARGETS)}


def evoked(config: dict, seed: int) -> dict:
    """Fig. 3: center cells, N-network, 3 and 30 STN -> GPe connections."""
    runs = _center_responses(config, seed, {"n3": dict(n=3), "n30": dict(n=30)})
    feats, out = {}, {}
    for c, r in runs.items():
        for p, f in (("stn", stn_features), ("gpe", gpe_features)):
            feats |= {f"{c}_{p}_{k}": v for k, v in f(r[p]).items()}
            feats[f"{c}_{p}_base_hz"] = 1000 * r[p]["base"]
            feats[f"{c}_{p}_se"] = r[p]["se"]
            out[f"{c}_{p}"] = _curve(range(400), r[p]["y"])
    feats["gpe_early_3_minus_30"] = feats["n3_gpe_early"] - np.nan_to_num(feats["n30_gpe_early"])
    feats["n3_stn_inh_over_late"] = feats["n3_stn_inh_ms"] / feats["n3_stn_late_exc_ms"]
    return {"features": _table(feats), **out}


def blocks(config: dict, seed: int) -> dict:
    """Fig. 4: inputs cut to the center three cells, three connections. Each cut response is read at the times
    of the uncut one's features."""
    runs = _center_responses(config, seed, {"control": {}, "no_ctx": dict(cuts={"ctx_stn": 3}),
                                            "no_gpe": dict(cuts={"gpe_stn": 3}), "no_msn": dict(cuts={"msn_gpe": 3})})
    s, g = stn_features(runs["control"]["stn"]), gpe_features(runs["control"]["gpe"])
    feats = {f"control_stn_{k}": v for k, v in s.items()} | {f"control_gpe_{k}": v for k, v in g.items()}
    amp = {}
    for c, r in runs.items():
        amp[c] = {"stn_early": window_change(r["stn"], s["t_early"]), "stn_late": window_change(r["stn"], s["t_late"]),
                  "gpe_early": window_change(r["gpe"], g["t_early"]), "gpe_inh": -window_change(r["gpe"], g["t_inh"]),
                  "stn_base": r["stn"]["base"], "gpe_base": r["gpe"]["base"]}
        # late inhibition: its area over the stretch where the uncut cell is inhibited, and the time below baseline in
        # the 200 ms after the uncut late excitation
        a = int(s["t_late"]) if np.isfinite(s["t_late"]) else 0
        cut = r["stn"]["y"][a:a + 200]
        amp[c]["stn_inh_area"] = stretch_drop(r["stn"], s["t_inh"], s["t_inh_end"])
        amp[c]["stn_inh_ms"] = float(sum(y - x for q, x, y in epochs(cut, r["stn"]["base"], r["stn"]["se"]) if q < 0))
    for c in ("no_ctx", "no_gpe", "no_msn"):
        for k, v in amp[c].items():
            ref = amp["control"][k]
            feats[f"{c}_{k}_ratio"] = v / ref if np.isfinite(ref) and ref > 0 else np.nan
    out = {f"{c}_{p}": _curve(range(400), r[p]["y"]) for c, r in runs.items() for p in r}
    return {"features": _table(feats), **out}


def rates(config: dict, seed: int) -> dict:
    """Fig. 6: single-cell rates of the inner third (|s| < 1/6), 96 trials on one network of each kind."""
    m = int(config["n_trials"])
    jobs = [(k, n, j) for j in range(m) for k in "NDS" for n in (3, 30)]

    def one(job):
        k, n, j = job
        net = make(config, seed, _trial_seed(seed, 2, "NDS".index(k), n, j), kind=k, n=n)
        x = mean_rates(net, config["lead_ms"], config["count_ms"])
        inner = {p: np.abs(net.wiring.s[p]) < 1 / 6 for p in x}
        return {p: x[p][inner[p]] for p in x}, net.wiring.in_degree("stn_gpe")[inner["gpe"]]

    rows = dict(zip(jobs, _map(one, jobs, config.get("workers", 1))))
    feats, out = {}, {}
    for k in "NDS":
        for n in (3, 30):
            for p, width in (("stn", config["stn_width_hz"]), ("gpe", config["gpe_width_hz"])):
                x = np.concatenate([rows[k, n, j][0][p] for j in range(m)])
                key = f"{k}{n}_{p}"
                feats |= {f"{key}_mean": x.mean(), f"{key}_sd": x.std(), f"{key}_modes": modes(x, width)}
                h, e = np.histogram(x, bins=np.arange(0, 101, 1.0))
                out[key] = _curve(e[:-1], h / len(x))
    deg = rows["D", 3, 0][1]
    cell = np.mean([rows["D", 3, j][0]["gpe"] for j in range(m)], axis=0)
    feats |= {f"D3_gpe_rate_{d}_inputs": cell[deg == d].mean() if (deg == d).any() else np.nan for d in range(4)}
    feats["D3_gpe_few_minus_many"] = cell[deg < 1].mean() - cell[deg > 1].mean() if (deg < 1).any() and (deg > 1).any() else np.nan
    feats["D3_over_N3_gpe_sd"] = feats["D3_gpe_sd"] / feats["N3_gpe_sd"]
    feats["D3_over_S3_gpe_sd"] = feats["D3_gpe_sd"] / feats["S3_gpe_sd"]
    feats["S3_over_N3_gpe_mean"] = feats["S3_gpe_mean"] / feats["N3_gpe_mean"]
    feats["S3_over_N3_stn_mean"] = feats["S3_stn_mean"] / feats["N3_stn_mean"]
    return {"features": _table(feats), **out}


def _maps(config: dict, seed: int, conditions: dict[tuple, tuple]) -> dict[tuple, dict]:
    """{condition: {pop: (cells, bins) averaged over trials}}, and each network's coordinates. A condition
    is a key starting with the network kind; its value is the pulse sites."""
    m = int(config["n_trials"])
    jobs = [(c, j) for j in range(m) for c in conditions]
    keys = list(conditions)
    s = {k: build_wiring(k, 3, network_rngs(seed, 0)[0]).s for k in {c[0] for c in keys}}

    def one(job):
        c, j = job
        net = make(config, seed, _trial_seed(seed, 3, keys.index(c), j), kind=c[0])
        return psth(net, conditions[c], lead_ms=config["lead_ms"], n_pulses=int(config["n_pulses"]),
                    period_ms=config["period_ms"])

    total: dict[tuple, dict] = {}
    for (c, _), h in zip(jobs, _map(one, jobs, config.get("workers", 1))):
        t = total.setdefault(c, {p: 0.0 for p in h})
        for p in h:
            t[p] = t[p] + h[p] / m
    return total, s


def spatial(config: dict, seed: int) -> dict:
    """Fig. 7 (and 5B): size of the response along the coordinate. Size: mean |change from the cell's own
    baseline| over the 200 ms after a pulse, less the same over the 200 ms before it (its noise floor)."""
    maps, s = _maps(config, seed, {(k,): ((0.0, 0.0),) for k in "NDS"})
    feats, out, edges = {}, {}, np.arange(-0.5, 0.5001, AREA_WIDTH)
    for k in "NDS":
        for p, h in maps[(k,)].items():
            base = h[:, :PRE_MS].mean(axis=1, keepdims=True)
            y = np.apply_along_axis(_smooth, 1, h) - base
            size = 1000 * (np.abs(y[:, PRE_MS:PRE_MS + 200]).mean(1) - np.abs(y[:, 2:PRE_MS - 2]).mean(1))
            near = lambda c: float(size[np.abs(s[k][p] - c) <= AREA_WIDTH / 2].mean())  # noqa: B023, E731
            feats |= {f"{k}_{p}_center": near(0.0), f"{k}_{p}_shifted": near(0.15), f"{k}_{p}_mirror": near(-0.15)}
            feats[f"{k}_{p}_width"] = half_width(size, s[k][p])
            which = np.digitize(s[k][p], edges) - 1
            out[f"{k}_{p}"] = _curve((edges[:-1] + edges[1:]) / 2,
                                     [size[which == b].mean() if (which == b).any() else np.nan for b in range(len(edges) - 1)])
    for p in ("stn", "gpe"):
        feats[f"D_{p}_shifted_minus_mirror"] = feats[f"D_{p}_shifted"] - feats[f"D_{p}_mirror"]
        feats[f"D_{p}_extra_over_N"] = feats[f"D_{p}_shifted_minus_mirror"] - (feats[f"N_{p}_shifted"] - feats[f"N_{p}_mirror"])
        feats[f"D_over_N_{p}_center"] = feats[f"D_{p}_center"] / feats[f"N_{p}_center"]
        feats[f"S_over_N_{p}_center"] = feats[f"S_{p}_center"] / feats[f"N_{p}_center"]
        feats[f"S_over_N_{p}_width"] = feats[f"S_{p}_width"] / feats[f"N_{p}_width"]
    return {"features": _table(feats), **out}


def modulation(with_prime: np.ndarray, alone: np.ndarray, s: np.ndarray, ds: float) -> tuple[float, float]:
    """(L_base, L_re) of Eq. 13-14 from two (cells, bins) maps, over the cells within A/2 of ds/2.
    Units: (spikes/ms)^2 ms."""
    near = np.abs(s - ds / 2) <= AREA_WIDTH / 2
    d = (with_prime[near].mean(0) - alone[near].mean(0)) ** 2
    return float(d[PRE_MS - T_MINUS:PRE_MS].sum()), float(d[PRE_MS:PRE_MS + T_PLUS].sum())


def two_site_panel(config: dict, seed: int) -> dict:
    """Fig. 9. Case (i) is the test pulse alone at ds/2, case (ii) has the priming pulse at -ds/2 too."""
    kinds, dss, lags = config["networks"], config["ds"], config["lags_ms"]
    cond = {(k, d, 0.0): ((d / 2, 0.0),) for k in kinds for d in dss}
    cond |= {(k, d, float(t)): two_site(d, t) for k in kinds for d in dss for t in lags}
    # a second set of case (i) gives the size of L from noise alone
    cond |= {(k, d, -1.0): ((d / 2, 0.0),) for k in kinds for d in dss}
    maps, s = _maps(config, seed, cond)
    feats, out = {}, {}
    for k in kinds:
        for p in ("stn", "gpe"):
            for d in dss:
                for t in (-1.0, *map(float, lags)):
                    lb, lr = modulation(maps[k, d, t][p], maps[k, d, 0.0][p], s[k][p], d)
                    tag = "noise" if t < 0 else f"{t:g}ms"
                    feats |= {f"{k}_{p}_base_{d:g}_{tag}": lb, f"{k}_{p}_re_{d:g}_{tag}": lr}
            for t in lags:
                for q in ("base", "re"):
                    out[f"{k}_{p}_{q}_{t:g}ms"] = _curve(dss, [np.log(feats[f"{k}_{p}_{q}_{d:g}_{t:g}ms"]) for d in dss])
    long, near, far = f"{max(lags):g}ms", f"{min(dss):g}", f"{max(dss):g}"
    der = {}
    noise = lambda k, p, q: float(np.mean([feats[f"{k}_{p}_{q}_{d:g}_noise"] for d in dss]))  # noqa: E731
    bump = lambda k, p, q, t: bump_z(feats[f"{k}_{p}_{q}_0.15_{t}"], tuple(feats[f"{k}_{p}_{q}_{d}_{t}"] for d in ("0.1", "0.2")),  # noqa: E731
                                     noise(k, p, q), T_MINUS if q == "base" else T_PLUS)
    for k in kinds:
        for p in ("stn", "gpe"):
            b = lambda d, t: np.log(feats[f"{k}_{p}_base_{d}_{t}"])  # noqa: B023, E731
            der[f"{k}_{p}_base_long_vs_short"] = b(near, long) - b(near, f"{min(lags):g}ms")
            der[f"{k}_{p}_base_near_vs_far"] = b(near, long) - b(far, long)
            if {0.1, 0.15, 0.2} <= set(dss):
                der[f"{k}_{p}_base_bump"] = bump(k, p, "base", long)
    if 35 in lags and {0.1, 0.15, 0.2} <= set(dss) and "D" in kinds:
        der["D_stn_re_bump_35ms"] = bump("D", "stn", "re", "35ms")
    return {"features": _table(feats), "derived": _table(der), **out}
