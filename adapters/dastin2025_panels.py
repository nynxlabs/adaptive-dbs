"""Runners for Dastin-van Rijn & Widge 2025: the standard search test (Sections 2.2-2.3) and the
boundary-variance test (Section 2.4). Each entry is ``fn(config, seed) -> series``.

The settings we scored and the scores so far are in ``controllers/parkinsons/dastin2025/README.md``. The paper's
boundary-avoiding search (Section 2.5) isn't built.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import bootstrap, linregress, qmc, spearmanr

from adapters.dastin2025 import EFFECT_SIZES, SPAN, candidates, draw_surface
from controllers.parkinsons.dastin2025.block_bo import (BLOCK_TRIALS, N_BLOCKS, RULES,
                                                        BlockBO, matern52)

SEARCH_RULES = RULES[:-1]                # the paper's five; "random" is its comparison


# ---------------------------------------------------------------- Section 2.3: standard search

def run_problem(effect_size: float, index: int, seed: int, cfg: dict) -> dict:
    """Every rule on one surface. Rules share the surface and the starting scores."""
    root = [seed, round(effect_size * 10), index]
    surface = draw_surface(effect_size, np.random.default_rng([*root, 0]), cfg["edge_reading"])
    cand = candidates(surface.bound, cfg["n_grid"], cfg["n_curve"])
    start = np.asarray(cfg["start_points"], float) / SPAN
    start_y = surface.sample(start, np.random.default_rng([*root, 1]))
    truth, perf_at = surface.mean(cand.u), surface.performance(cand.u)
    out = {}
    for r, rule in enumerate(cfg.get("rules", RULES)):
        noise, picks = (np.random.default_rng([*root, 2 + stream, r]) for stream in (0, 1))
        bo = BlockBO(cand.u, start, start_y, rule, picks, np.flatnonzero(~cand.on_boundary))
        perf, share = [], []
        for _ in range(cfg.get("n_blocks", N_BLOCKS)):
            at_edge = 0
            for _ in range(cfg.get("block_trials", BLOCK_TRIALS)):
                j = bo.ask()
                at_edge += bool(cand.on_boundary[j])
                bo.tell(truth[j] + noise.standard_normal())
            bo.end_block()
            perf.append(float(perf_at[bo.best()]))
            share.append(100.0 * at_edge / cfg.get("block_trials", BLOCK_TRIALS))
        out[rule] = (perf, share)
    return out


def _problem(args):
    return run_problem(*args)


def run_all(cfg: dict, seed: int) -> dict[str, np.ndarray]:
    """Arrays (rule, effect size, surface, block): performance, and % of the block's picks on a
    boundary."""
    jobs = [(es, i, seed, cfg) for es in EFFECT_SIZES for i in range(cfg["surfaces_per_effect"])]
    # numpy reads this at import, so it must be set before the workers start
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(cfg["workers"], mp_context=get_context("spawn")) as pool:
        done = list(pool.map(_problem, jobs))
    rules = cfg.get("rules", RULES)
    raw = np.array([[d[r] for d in done] for r in rules])     # rule, job, (perf, share), block
    shape = (len(rules), len(EFFECT_SIZES), cfg["surfaces_per_effect"], raw.shape[-1])
    return {"perf": raw[:, :, 0].reshape(shape), "share": raw[:, :, 1].reshape(shape)}


def summarize(perf: np.ndarray, share: np.ndarray, clip: float, seed: int = 0) -> dict[str, float]:
    """The numbers the panel's gates read. Arrays as from ``run_all``, all six rules in order.

    Medians over surfaces (Section 2.3 names the median). ``clip`` keeps performance inside
    (clip, 1 - clip) so that its logit exists.
    """
    f: dict[str, float] = {}
    rules, last = list(RULES), perf[..., -1]
    flat = perf.reshape(len(rules), -1, perf.shape[-1])
    for i, r in enumerate(rules):
        f[f"{r}_first"], f[f"{r}_final"] = (float(np.median(flat[i, :, b])) for b in (0, -1))
        f[f"{r}_share_first"] = float(share[i, ..., 0].mean())
        f[f"{r}_share_final"] = float(share[i, ..., -1].mean())
        ci = bootstrap((flat[i, :, -1],), np.median, n_resamples=1000, method="percentile",
                       rng=np.random.default_rng([seed, 1000 + i])).confidence_interval
        f[f"{r}_final_lo"], f[f"{r}_final_hi"] = float(ci.low), float(ci.high)
        for e, es in enumerate(EFFECT_SIZES):
            f[f"{r}_es{round(es * 10)}"] = float(np.median(last[i, e]))
            f[f"{r}_share_es{round(es * 10)}"] = float(share[i, e, :, -1].mean())
    five = SEARCH_RULES
    f["best_first"] = max(f[f"{r}_first"] for r in five)
    f["best_final"] = max(f[f"{r}_final"] for r in five)
    f["best_es1"], f["best_es2"] = (max(f[f"{r}_es{e}"] for r in five) for e in (1, 2))
    f["worst_above_es3"] = min(f[f"{r}_es{e}"] for r in five for e in (4, 5, 6))
    f["min_gain_over_random"] = min(f[f"{r}_final"] for r in five) - f["random_final"]
    others = [r for r in five if r != "max_variance"]
    f["max_variance_gap"] = min(f[f"{r}_final"] for r in others) - f["max_variance_final"]
    f["good_es1_gain"] = min(f["gibbon_es1"], f["eps_greedy_es1"]) - f["random_es1"]
    f["poor_es1_gain"] = max(f["ucb_es1"], f["max_variance_es1"]) - f["random_es1"]
    f["min_share_drop"] = min(f[f"{r}_share_first"] - f[f"{r}_share_final"] for r in five)
    f["poor_share_gap"] = (min(f["ucb_share_final"], f["max_variance_share_final"])
                           - max(f[f"{r}_share_final"] for r in ("gibbon", "eps_greedy", "pf_gibbon")))
    f["gibbon_lead"] = f["gibbon_final"] - max(f[f"{r}_final"] for r in five if r != "gibbon")
    f["gibbon_lead_es2"] = f["gibbon_es2"] - max(f[f"{r}_es2"] for r in five if r != "gibbon")
    f["min_low_es_share_gap"] = min(f[f"{r}_share_es1"] - f[f"{r}_share_es6"] for r in others)
    p = np.clip(last[:-1].ravel(), clip, 1.0 - clip)
    fit = linregress(share[:-1, ..., -1].ravel(), np.log(p / (1.0 - p)))
    f["reg_slope"], f["reg_r2"], f["reg_p"] = float(fit.slope), float(fit.rvalue**2), float(fit.pvalue)
    f["n_regression"] = float(p.size)
    return f


def _table(f: dict[str, float]) -> dict:
    return {"features": {"x": list(f), "y": list(f.values())}}


def standard_bo(config: dict, seed: int) -> dict:
    d = run_all(config, seed)
    return _table(summarize(d["perf"], d["share"], config["logit_clip"], seed))


# ---------------------------------------------------------------- Section 2.4: variance at the edges

KERNELS = ("matern52", "rbf", "rq")


def correlation(kernel: str, a, b, length: float, rq_alpha: float = math.log(2.0)) -> np.ndarray:
    if kernel == "matern52":
        return matern52(a, b, length)
    sq = np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2.0 * a @ b.T, 0.0) / length**2
    if kernel == "rbf":
        return np.exp(-0.5 * sq)
    if kernel == "rq":
        return (1.0 + sq / (2.0 * rq_alpha)) ** -rq_alpha
    raise ValueError(f"kernel must be one of {KERNELS}")


def lattice(dim: int, n_side: int) -> tuple[np.ndarray, np.ndarray]:
    """Evenly spaced points of the unit box, and which lie on its boundary."""
    g = np.linspace(0.0, 1.0, n_side)
    u = np.stack(np.meshgrid(*[g] * dim, indexing="ij"), -1).reshape(-1, dim)
    return u, np.any((u == 0.0) | (u == 1.0), axis=1)


def sobol(dim: int, n: int) -> np.ndarray:
    """Unscrambled Sobol points, the default of pytorch's SobolEngine; the first is the origin."""
    return qmc.Sobol(dim, scramble=False).random(n)


class EdgeVariance:
    """Posterior variance on a lattice for given sample places (the scores don't matter)."""

    def __init__(self, x, kernel: str, length: float, noise_var: float, n_side: int):
        self.u, self.edge = lattice(x.shape[1], n_side)
        self._corr = lambda a, b: correlation(kernel, a, b, length)
        self._noise = noise_var
        c = cholesky(self._corr(x, x) + noise_var * np.eye(len(x)), lower=True, check_finite=False)
        self._v = [solve_triangular(c, self._corr(x, self.u), lower=True, check_finite=False)]
        self.var = 1.0 - (self._v[0] ** 2).sum(0)

    def ratio(self) -> float:
        """Mean variance on the boundary over the mean in the rest of the box.

        For the ratio itself the paper sums the variance instead, so there this is a misreading of ours, kept
        because the scores so far use it (README). ``samples_to_balance`` needs the mean.
        """
        return float(self.var[self.edge].mean() / self.var[~self.edge].mean())

    def add_at_worst_edge(self) -> None:
        """One more sample where the boundary variance is highest."""
        edge = np.flatnonzero(self.edge)
        j = edge[np.argmax(self.var[edge])]
        row = self._corr(self.u[j:j + 1], self.u)[0]
        for v in self._v:
            row = row - v[:, j] @ v
        row /= math.sqrt(max(self.var[j], 0.0) + self._noise)
        self._v.append(row[None])
        if len(self._v) > 64:
            self._v = [np.vstack(self._v)]
        self.var = self.var - row * row

    def samples_to_balance(self, limit: int) -> float:
        """Boundary samples needed until the ratio is below 1; infinity if ``limit`` isn't enough."""
        for n in range(limit):
            if self.ratio() < 1.0:
                return float(n)
            self.add_at_worst_edge()
        return float(limit) if self.ratio() < 1.0 else math.inf


def _more(a: float, b: float) -> float:
    """1 if ``b`` is larger than ``a``, 0 if not, NaN if neither was reached (inf, inf)."""
    return float("nan") if math.isinf(a) and math.isinf(b) else float(b > a)


def boundary_variance(config: dict, seed: int) -> dict:
    """Ratios against sample count, kernel, dimension and length, and the samples that undo them.

    Deterministic: ``seed`` is ignored. A ``balance_*`` value is reported as the limit when the limit
    wasn't enough, and ``balance_at_limit`` counts those.
    """
    counts, mid = config["counts"], config["mid_length"]
    lengths = np.linspace(0.1, 0.9, 20)      # Section 2.4
    noise, side, limit = config["noise_var"], config["n_side"], config["balance_limit"]
    pts = {d: sobol(d, max(counts)) for d in (1, 2, 3)}

    def edges(d, n, kernel="matern52", length=mid):
        return EdgeVariance(pts[d][:n], kernel, length, noise, side)

    f: dict[str, float] = {}
    for k in KERNELS:
        r = [edges(2, n, k).ratio() for n in counts]
        f.update({f"{k}_n{n}": v for n, v in zip(counts, r)})
        f[f"{k}_growth"] = r[-1] / r[0]
        f[f"{k}_steps_up"] = float(np.mean(np.diff(r) > 0))
    by_dim = np.array([[edges(d, n).ratio() for n in counts] for d in (1, 2, 3)])
    f.update({f"matern52_{d}d_n{n}": float(by_dim[d - 1, i]) for d in (1, 3) for i, n in enumerate(counts)})
    f["share_3d_largest"] = float(np.mean(by_dim[2] > by_dim[:2].max(0)))
    f["share_dims_ordered"] = float(np.mean((by_dim[2] > by_dim[1]) & (by_dim[1] > by_dim[0])))
    trend, need = [], {}
    for d in (1, 2, 3):
        for n in config["length_counts"]:
            r = np.array([edges(d, n, length=float(s)).ratio() for s in lengths])
            trend.append(float(spearmanr(lengths, r).statistic))
            f[f"length_trend_{d}d_n{n}"], f[f"length_peak_{d}d_n{n}"] = trend[-1], float(lengths[r.argmax()])
            f[f"length_gain_{d}d_n{n}"] = float(r.max() / r[0])
        for n in config["balance_counts"]:
            need[d, f"n{n}"] = edges(d, n).samples_to_balance(limit)
        for s in (0.1, 0.9):
            need[d, f"l{s}"] = edges(d, config["mid_count"], length=s).samples_to_balance(limit)
    f.update({f"balance_{d}d_{k}": min(v, float(limit)) for (d, k), v in need.items()})
    f["balance_at_limit"] = float(sum(map(math.isinf, need.values())))
    first, last = (f"n{config['balance_counts'][i]}" for i in (0, -1))
    # np.min keeps a NaN, so a comparison the limit hides can't pass a gate
    f["balance_grows_with_samples"] = float(np.min([_more(need[d, first], need[d, last]) for d in (1, 2, 3)]))
    f["balance_grows_with_length"] = float(np.min([_more(need[d, "l0.1"], need[d, "l0.9"]) for d in (1, 2, 3)]))
    f["balance_grows_with_dimension"] = float(np.min([_more(need[d, last], need[d + 1, last]) for d in (1, 2)]))
    f["min_growth"] = min(f[f"{k}_growth"] for k in KERNELS)
    f["min_length_trend"] = float(np.min(trend))
    f["max_ratio"] = max(float(by_dim.max()), *(f[f"{k}_n{n}"] for k in KERNELS for n in counts))
    return _table(f)
