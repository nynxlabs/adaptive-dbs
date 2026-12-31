"""The stimulation experiments of Duchet et al. 2021 (Figs. 6, 8 and 9), on the patient fits of Duchet et al. 2020.

One call runs one part of the comparison on a set of trial seeds and returns the mean power of every condition as a share
of the unstimulated power of the same patient and seed, plus what the panel's gates read:

- `quick`: Algorithm 2 on quick field estimates (Fig. 9), three field types, with the mixed model of Eq. 6;
- `full`: the same on full estimates (Fig. 6);
- `locked`: phase-locked pulses at the best of twelve phases, against quick isostable fields at one b.

Trials share their noise: trial seed s drives every condition. Fields use the seed `field_seed`, and the search
for the best phase its own seeds. Finished cells are kept in `cache_dir`, so a stopped run picks up where it was.
What we didn't find in the papers and chose ourselves is in `plants/essential_tremor/duchet2021/README.md`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from adapters.amplitude_fields import (
    Focus,
    HilbertField,
    augmented_response,
    isostable_amplitude,
    isostable_amplitude_quick,
    response_field,
    same_coverage,
)
from adapters.duchet2021_fast import LeadIn, run, trajectory
from adapters.mixed_model import f_tests
from plants.essential_tremor.duchet2021 import drift, fixed_point, jacobian
from plants.essential_tremor.duchet2021 import params as P
from plants.essential_tremor.duchet2021 import similar_work as S

METHODS = ("isostable", "hilbert_mean", "hilbert_fp")
ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("adapters/duchet2021_experiment.py", "adapters/duchet2021_fast.py", "adapters/amplitude_fields.py",
           *(f"plants/essential_tremor/duchet2021/{m}.py" for m in ("model", "params", "similar_work")))


def _code() -> str:
    """Hash of the files every result depends on, part of each cache key: a change in any of them starts afresh."""
    return hashlib.sha256(b"\0".join((ROOT / f).read_bytes() for f in SOURCES)).hexdigest()[:16]


class Patient:
    """One fit with its focus, phase-space grid and lead-in at the step `dt_s` of the stimulation runs."""

    def __init__(self, number: int, dt_s: float, config: dict):
        self.number, self.dt_s, self.params = number, dt_s, S.PATIENT_FITS[number]
        self.x = fixed_point(self.params)
        self.focus = Focus.from_jacobian(self.x, jacobian(self.params, self.x))   # raises if it isn't a stable focus
        self.lead_in = LeadIn.from_periods(self.focus.period_s, dt_s, S.RAMP_UP_PERIODS, S.STATS_PERIODS, S.FIRST_TRIAL_PERIODS)
        self.seed, self.hilbert_dt_s = int(config["field_seed"]), float(config["hilbert_dt_s"])
        # region of interest (ours): the box one long unstimulated run visits, in whole bins around the fixed point
        x = trajectory(self.params, self.x, round(config["region_periods"] * self.focus.period_s / self.hilbert_dt_s),
                       self.hilbert_dt_s, self.rng(0))
        self.axes = []
        for k, h in enumerate(P.BIN[number]):
            lo, hi = math.floor(x[:, k].min() / h), math.ceil(x[:, k].max() / h)
            self.axes.append(h * np.arange(lo, hi + 1))

    def rng(self, *key: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.number, *key])

    def drift(self, x: np.ndarray) -> np.ndarray:
        return drift(self.params, x)

    def grid(self) -> np.ndarray:
        return np.stack(np.meshgrid(*self.axes, indexing="ij"), -1)


def _threads(n: int, work: Callable, items) -> list:
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(work, items))


def isostable_field(patient: Patient, estimate: str, threads: int, *, rtol: float, atol: float, periods: float | None = None,
                    thin: int = 1) -> np.ndarray:
    """r over the patient's grid at the paper's settings (section 3.1 for `full`, Table B for `quick`), or over every `thin`-th bin each way."""
    grid = patient.grid()[::thin, ::thin]
    if estimate == "quick":
        n, dt = P.QUICK_ISOSTABLE[patient.number]
        return np.concatenate(_threads(threads, lambda part: isostable_amplitude_quick(patient.drift, part, patient.focus, n, dt),
                                       np.array_split(grid, threads)))
    n = P.FULL_PERIODS[patient.number] if periods is None else periods
    blocks = np.array_split(grid, max(1, len(grid) // 8))   # the same blocks whatever the thread count: each has its own step size
    return np.concatenate(_threads(threads, lambda part: isostable_amplitude(patient.drift, part, patient.focus, n, rtol=rtol, atol=atol,
                                                                             rescaled=True), blocks))


def hilbert_fields(patient: Patient, estimate: str, threads: int) -> dict[str, np.ndarray]:
    """Mean-centered and FP-centered fields from the same simulations (section 2.3; Table B for `quick`)."""
    count, periods = P.QUICK_HILBERT[patient.number] if estimate == "quick" else (P.FULL_HILBERT["simulations"], P.FULL_HILBERT["periods"])
    steps = round(periods * patient.focus.period_s / patient.hilbert_dt_s)
    keep = round(P.DT_S / patient.hilbert_dt_s)   # samples stay 1 ms apart, so a finer step adds no data to a quick field
    kind = 1 if estimate == "quick" else 2
    lo, hi = (np.array([ax[k] for ax in patient.axes]) for k in (0, -1))

    def part(numbers) -> dict[str, HilbertField]:
        fields = {"hilbert_mean": HilbertField(*patient.axes), "hilbert_fp": HilbertField(*patient.axes, centre=patient.x[0])}
        for j in numbers:
            rng = patient.rng(kind, j)
            x = trajectory(patient.params, rng.uniform(lo, hi), steps, patient.hilbert_dt_s, rng)[::keep]
            for field in fields.values():
                field.add(x)
        return fields

    total = None
    for fields in _threads(threads, part, np.array_split(np.arange(count), min(count, 32))):   # 32 parts whatever the thread count
        if total is None:
            total = fields
        else:
            for name, f in fields.items():
                total[name]._sum += f._sum
                total[name].count += f.count
    return {name: f.field for name, f in total.items()}


class Cells:
    """Finished pieces on disk, one JSON file each, under a key of everything they depend on."""

    def __init__(self, root: str | None, common: dict):
        self.root, self.common = Path(root) if root else None, common

    def get(self, compute: Callable[[], dict], **key) -> dict:
        if self.root is None:
            return compute()
        text = json.dumps({"code": _code(), **self.common, **key}, sort_keys=True)
        path = self.root / f"{hashlib.sha256(text.encode()).hexdigest()[:20]}.json"
        if path.exists():
            return json.loads(path.read_text())["value"]
        value = compute()
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"key": json.loads(text), "value": value}))
        tmp.replace(path)
        return value


class Experiment:
    """Everything `experiment` runs, for one config and one list of trial seeds."""

    SHARED = ("dt_s", "hilbert_dt_s", "lookahead_dt_s", "trial_s", "field_seed", "region_periods", "rtol", "atol")

    def __init__(self, config: dict, seeds: list[int]):
        self.c, self.seeds, self.threads = config, seeds, int(config["threads"])
        self.dt_s = float(config["dt_s"])
        self.steps = round(config["trial_s"] / self.dt_s)
        self.cells = Cells(config.get("cache_dir"), {k: config[k] for k in self.SHARED})
        self.patients = {n: Patient(n, self.dt_s, config) for n in config["patients"]}

    def ratios(self, patient: int) -> list[float]:
        return [P.STIM_RATIOS[patient][k] for k in self.c.get("magnitudes", range(3))]

    def trials(self, patient: Patient, seeds, **how) -> dict:
        """{seed: [power, pulses]} of one condition."""
        def one(seed: int):
            r = run(patient.params, patient.x, self.dt_s, patient.lead_in, self.steps, np.random.default_rng(seed),
                    threshold_sd=S.THRESHOLD_SD, max_stim_hz=P.MAX_STIM_HZ, **how)
            return [r.power, r.pulses]
        return {str(s): r for s, r in zip(seeds, _threads(self.threads, one, seeds))}

    def unstimulated(self, n: int, seeds=None) -> dict:
        seeds = self.seeds if seeds is None else seeds
        return self.cells.get(lambda: self.trials(self.patients[n], seeds), what="none", patient=n, seeds=seeds)

    def fields(self, n: int, estimate: str) -> dict[str, np.ndarray]:
        p = self.patients[n]
        out = hilbert_fields(p, estimate, self.threads)
        return {"isostable": isostable_field(p, estimate, self.threads, rtol=self.c["rtol"], atol=self.c["atol"]), **out}

    def phase_space(self, n: int, estimate: str, methods, bs) -> dict:
        """{method: {ratio: {b: {seed: [power, pulses]}}}} for one patient; fields are built only if a cell is missing."""
        p, out, fields = self.patients[n], {}, None
        every = round(self.c["lookahead_dt_s"] / self.dt_s)
        for method in methods:
            for ratio in self.ratios(n):
                def compute(method=method, ratio=ratio) -> dict:
                    nonlocal fields
                    fields = fields or self.fields(n, estimate)
                    dE = ratio * P.DELTA_E0[n]
                    gamma0 = response_field(fields[method], p.axes[0], dE)
                    if method == "isostable":   # section 3.4: its bins are emptied where the Hilbert field has none
                        gamma0 = same_coverage(gamma0, response_field(fields["hilbert_mean"], p.axes[0], dE))
                    gamma = augmented_response(p.drift, *p.axes, gamma0, p.focus.period_s, self.dt_s, every)
                    return {str(b): self.trials(p, self.seeds, amplitude=dE, field=(gamma, *p.axes), b=b, stride=every) for b in bs}
                out.setdefault(method, {})[ratio] = self.cells.get(compute, what=estimate, patient=n, method=method, ratio=ratio,
                                                                   b=list(bs), seeds=self.seeds)
        return out

    def locked(self, n: int, ratio: float) -> dict:
        """The best of twelve phases on the search seeds, then the trials at that phase."""
        p, search, dE = self.patients[n], list(self.c["phase_seeds"]), ratio * P.DELTA_E0[n]
        phases = [2.0 * math.pi * k / P.PHASE_BINS for k in range(P.PHASE_BINS)]

        def find() -> dict:
            return {"power": [float(np.mean([r[0] for r in self.trials(p, search, amplitude=dE, phase_rad=phi).values()])) for phi in phases]}
        power = self.cells.get(find, what="phase search", patient=n, ratio=ratio, seeds=search)["power"]
        best = int(np.argmin(power))
        out = self.cells.get(lambda: self.trials(p, self.seeds, amplitude=dE, phase_rad=phases[best]), what="locked", patient=n,
                             ratio=ratio, phase=best, seeds=self.seeds)
        return {"best_deg": 360.0 * best / P.PHASE_BINS, "trials": out}


def _share(trials: dict, base: dict) -> np.ndarray:
    return np.array([trials[s][0] / base[s][0] for s in base])


def experiment(config: dict, seed: int) -> dict:
    """`config["part"]`: quick, full or locked. The trials use the seeds `seed` ... `seed + trials - 1`."""
    e = Experiment(config, list(range(seed, seed + int(config["trials"]))))
    part, bs = config["part"], [float(b) for b in config["b"]]
    base = {n: e.unstimulated(n) for n in e.patients}
    shares, sds, pulses, features = {}, {}, {}, {"unstimulated_runs": float(len(e.patients) * len(e.seeds))}
    for n in e.patients:
        features[f"unstimulated_power_p{n}"] = float(np.mean([r[0] for r in base[n].values()]))

    def note(label: str, trials: dict, n: int) -> np.ndarray:
        share = _share(trials, base[n])
        shares[label], sds[label] = float(share.mean()), float(share.std(ddof=1)) if len(share) > 1 else 0.0
        pulses[label] = float(np.mean([r[1] for r in trials.values()]) / config["trial_s"])
        return share

    if part in ("quick", "full"):
        rows: dict[str, list] = {k: [] for k in ("power", "method", "stim", "b", "patient")}
        means: dict[str, list] = {k: [] for k in rows}
        better = better_fp = cases = 0
        differences = []
        for n in e.patients:
            cells = e.phase_space(n, part, METHODS, bs)
            for ratio in e.ratios(n):
                for b in bs:
                    got, mean = {}, {}
                    for m in METHODS:
                        trials = cells[m][ratio][str(b)]
                        got[m] = note(f"p{n} x{ratio:g} b{b:g} {m}", trials, n)
                        powers = [r[0] for r in trials.values()]
                        mean[m] = float(np.mean(powers))
                        for store, ys in ((rows, powers), (means, [float(np.mean(powers))])):
                            store["power"] += ys
                            for k, v in (("method", m), ("stim", float(ratio)), ("b", b), ("patient", n)):
                                store[k] += [v] * len(ys)
                    cases += 1
                    better += mean["isostable"] < mean["hilbert_mean"]
                    better_fp += mean["isostable"] < mean["hilbert_fp"]
                    differences.append(got["isostable"] - got["hilbert_mean"])
        features |= {"cases": float(cases), "isostable_better": float(better), "isostable_better_than_fp": float(better_fp),
                     "mean_share_difference": float(np.mean(differences))}
        per_seed = np.mean(differences, axis=0)   # trials share their noise, so this is a paired comparison; Eq. 6 isn't
        if len(per_seed) > 1:
            features["mean_share_difference_se"] = float(per_seed.std(ddof=1) / math.sqrt(len(per_seed)))
        for name, r in (("", rows), ("_condition_means", means)):
            try:
                tests = f_tests(r["power"], {k: r[k] for k in ("method", "stim", "b")}, r["patient"])
            except (ValueError, np.linalg.LinAlgError):   # too few conditions, as in a smoke test
                continue
            for term, t in tests.items():
                features[f"p_{term}{name}"] = t["p"]
            features[f"F_method{name}"], features[f"df2_method{name}"] = tests["method"]["F"], tests["method"]["df2"]
    elif part == "locked":
        wins = other = 0
        for n in e.patients:
            cells = e.phase_space(n, "quick", ("isostable",), bs)["isostable"]
            for k, ratio in enumerate(e.ratios(n)):
                locked, iso = e.locked(n, ratio), cells[ratio][str(bs[0])]
                a = note(f"p{n} x{ratio:g} b{bs[0]:g} isostable", iso, n)
                b = note(f"p{n} x{ratio:g} locked", locked["trials"], n)
                features[f"best_phase_deg p{n} x{ratio:g}"] = locked["best_deg"]
                if n == 1 and k == 0:   # section 3.4.3 names it: about the same there
                    features["exception_difference"] = float(np.mean(a - b))
                else:
                    other += 1
                    wins += np.mean([r[0] for r in iso.values()]) < np.mean([r[0] for r in locked["trials"].values()])
        features |= {"named_cases": float(other), "isostable_beats_locked": float(wins)}
    else:
        raise ValueError(f"unknown part {part!r}")

    def table(d: dict) -> dict:
        return {"x": list(d), "y": list(d.values()), "kind": "table"}
    return {"share": table(shares), "share_sd": table(sds), "pulse_rate_hz": table(pulses), "features": table(features)}


def field_checks(config: dict, seed: int) -> dict:
    """What has to hold before any trial: each fit is the printed one, a stable focus, and our full r has settled at the paper's n.

    No trial and no comparison of methods. `settled_p*`: the largest relative change of r over the grid between n - `back`
    periods and the paper's n, on every `thin`-th bin each way; `tolerance_p*`: between the tolerances used and ten times looser ones.
    """
    f: dict[str, float] = {}
    e = Experiment({**config, "trials": 1, "trial_s": 1.0}, [seed])
    for n, p in e.patients.items():
        J, want = jacobian(p.params, p.x), np.array(S.JACOBIANS[n])
        f[f"jacobian_error_p{n}"] = float(np.abs(J / want - 1.0).max())
        f[f"decay_percent_p{n}"] = -100.0 * p.focus.sigma / p.focus.omega
        f[f"decay_error_p{n}"] = abs(-p.focus.sigma / p.focus.omega - S.DECAY_RATIO[n])
        f[f"frequency_hz_p{n}"], f[f"decay_per_s_p{n}"] = p.focus.omega / (2 * math.pi), p.focus.sigma
        for dt in config["steps_s"]:   # the decay rate forward Euler gives at each step
            f[f"euler_decay_per_s_p{n}_{1000 * dt:g}ms"] = float(np.log(abs(1.0 + complex(p.focus.sigma, p.focus.omega) * dt)) / dt)
        thin = int(config["thin"])
        tol = {"rtol": config["rtol"], "atol": config["atol"], "thin": thin}
        r = isostable_field(p, "full", e.threads, **tol)
        earlier = isostable_field(p, "full", e.threads, periods=P.FULL_PERIODS[n] - config["back"], **tol)
        loose = isostable_field(p, "full", e.threads, rtol=10 * tol["rtol"], atol=10 * tol["atol"], thin=thin)
        far = np.hypot(*(np.moveaxis(p.grid()[::thin, ::thin] - p.x, -1, 0) / np.array(P.BIN[n])[:, None, None])) > 3.0   # r is 0 at the focus itself
        f[f"settled_p{n}"] = float(np.abs(earlier / r - 1.0)[far].max())
        f[f"tolerance_p{n}"] = float(np.abs(loose / r - 1.0)[far].max())
        f[f"bins_E_p{n}"], f[f"bins_I_p{n}"] = (float(len(ax)) for ax in p.axes)
    f["max_jacobian_error"] = max(v for k, v in f.items() if k.startswith("jacobian_error"))
    f["max_decay_error"] = max(v for k, v in f.items() if k.startswith("decay_error"))
    return {"features": {"x": list(f), "y": list(f.values()), "kind": "table"}}
