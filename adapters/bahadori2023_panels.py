"""pawtrace panel entries for Bahadori-Jahromi et al. 2023 (`fn(config, seed) -> series`), and the
search for the values we didn't find in it.

bahadori-baseline    normal and PD: firing rates, beta peak (§3.1, Fig. 2-3)
bahadori-dbs         no DBS, cDBS and aDBS at 130 Hz: energy, reliability, efficiency (§3.2-3.3, Fig. 7-8)
bahadori-frequency   aDBS at 80-160 Hz (§3.3, Fig. 8)

    python -m adapters.bahadori2023_panels calibrate --out gaps.yaml     # the search (hours)

We didn't find nine values the network needs (`params.Gaps`), or how the stimulation current enters it
(`dbs_scale`). `calibrate` looks for them using only printed facts about the
unstimulated network, plus one about cDBS (the STN follows it at 130 Hz). It never looks at the aDBS
results, so those stay a test.

Our measurement rules, where we didn't find the paper's:
- rates are spikes per cell per second after the transient;
- spectra are Welch (Hann, 1 s segments, half overlap) of the 1 kHz LFP; the peak is the largest bin
  from 5 to 50 Hz;
- an input's response window runs from its onset to the next onset; R (Eq. 22) pools all thalamic cells
  and whole windows, and `reliability` is 100 (R - R of the unstimulated run);
- `eta` is Eq. 24, and `eta_suppression` is the share of beta suppressed per unit of energy; both use the
  energy relative to cDBS at 130 Hz.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import welch

from adapters.interface import SignalNeed
from adapters.pairing import Adapter
from controllers.parkinsons.baselines.open_loop import NoStim
from controllers.parkinsons.bahadori2023 import bahadori2023_adbs, bahadori2023_cdbs
from plants.parkinsons.bahadori2023 import GAP_NAMES, BahadoriPlant
from plants.parkinsons.bahadori2023.controlled import ARV, LFPS, POWER
from plants.parkinsons.bahadori2023.params import BETA_BAND_HZ, I_SM, N

NEED = SignalNeed(ARV, "lfp")
PLANT_KEYS = ("gaps", "dbs_scale", "ts_ms", "pulse", "transient_ms", "dt_ms", "filter_order", "th_inactivation")
RATES = {"normal": {"stn": 12.0, "gpe": 60.0, "gpi": 20.0}, "pd": {"stn": 19.0, "gpe": 32.0, "gpi": 28.0}}  # §3.1
PEAK_HZ = 20.0           # §3.1
CDBS_HZ = 130.0          # §3.2: the STN is entrained at this rate


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- measures

def spectrum(lfp: np.ndarray, fs: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    return welch(lfp, fs=fs, window="hann", nperseg=min(len(lfp), int(fs)), detrend="constant")


def peak_hz(f: np.ndarray, p: np.ndarray, band=(5.0, 50.0)) -> float:
    sel = (f >= band[0]) & (f <= band[1])
    return float(f[sel][np.argmax(p[sel])])


def beta_power(f: np.ndarray, p: np.ndarray) -> float:
    sel = (f >= BETA_BAND_HZ[0]) & (f <= BETA_BAND_HZ[1])
    return float(p[sel].sum() * (f[1] - f[0]))


def reliability(t_ms: np.ndarray, cell: np.ndarray, onsets_ms: np.ndarray, n_cells: int) -> float:
    """Eq. 22 with b and m counted over all cells: the share of (input, cell) pairs with exactly one
    spike. `onsets_ms` are the window edges, so the last one only closes a window."""
    n_in = len(onsets_ms) - 1
    if n_in < 1:
        raise ValueError("need at least one whole input period")
    k = np.searchsorted(onsets_ms, t_ms, side="right") - 1
    ok = (k >= 0) & (k < n_in)
    count = np.zeros((n_in, n_cells), dtype=int)
    np.add.at(count, (k[ok], np.asarray(cell)[ok]), 1)
    return float(np.mean(count == 1))


def input_onsets(t0_ms: float, duration_ms: float) -> np.ndarray:
    """Onsets of Eq. 17's pulses (half a period less the width into each period) on a clock that reads
    0 at network time `t0_ms`, from 0 to `duration_ms`."""
    first = I_SM["period_ms"] / 2 - I_SM["width_ms"]
    k = np.arange(np.ceil((t0_ms - first) / I_SM["period_ms"]), (t0_ms + duration_ms - first) / I_SM["period_ms"])
    return first + k * I_SM["period_ms"] - t0_ms


def efficiency(beta_off: np.ndarray, beta_on: np.ndarray, energy: float) -> tuple[float, float]:
    """(Eq. 24, the suppressed share of beta), both in % per unit of `energy`."""
    if energy <= 0:
        return float("nan"), float("nan")
    drop = float(np.mean((beta_off - beta_on) / beta_off))
    return 100.0 * (1.0 - drop) / energy, 100.0 * drop / energy


# ---------------------------------------------------------------- runs

def _plant(config: dict, state: str, **kw) -> BahadoriPlant:
    return BahadoriPlant({**{k: config[k] for k in PLANT_KEYS if k in config}, "state": state, **kw})


def simulate(config: dict, state: str, controller, seed: int, **kw) -> dict:
    """One run of `run_s` seconds and its measures."""
    plant = _plant(config, state, **kw)
    ts = plant.capabilities.min_step_s
    dur = round(float(config["run_s"]) / ts) * ts
    trace = Adapter(controller, plant).run(dur, seed=seed)
    out = {"arv": trace.signal(ARV), "energy": float(np.sqrt(trace.signal(POWER).mean()))}
    for name in LFPS:
        p = name[:3]
        f, psd = spectrum(trace.signal(name))
        out |= {f"{p}_peak": peak_hz(f, psd), f"{p}_beta": beta_power(f, psd)}
    for p in ("stn", "gpe", "gpi"):
        out[f"{p}_rate"] = sum(len(s[p][0]) for s in plant.spikes) / N[p] / dur
    t, i = (np.concatenate([s["th"][j] for s in plant.spikes]) for j in (0, 1))
    out["R"] = reliability(t, i, input_onsets(plant._k0 * plant.net.dt, dur * 1000.0), N["th"])
    return out


def _off(config):
    return NoStim(control_period_s=float(config.get("ts_ms", 50.0)) / 1000.0)


def _each(config: dict, seed: int, one) -> list[dict]:
    """`one(sim_seed)` for the panel seed's `n_sims` simulations."""
    n = int(config["n_sims"])
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([2023, seed]).spawn(n)]
    with ThreadPoolExecutor(int(config.get("workers", 1))) as pool:
        return list(pool.map(one, seeds))


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


def _summary(rows: list[dict]) -> dict:
    return {"features": _table({k: float(np.mean([r[k] for r in rows])) for k in rows[0]}),
            "sd": _table({k: float(np.std([r[k] for r in rows])) for k in rows[0]})}


def resolve(config: dict) -> dict:
    """The config with its gap values: given inline, or read from `gaps_file` (a `calibrate` output,
    `candidate` picks which)."""
    c = dict(config)
    if c.get("gaps") is None:
        path = Path(c.get("gaps_file") or "")
        if not path.is_file():
            raise FileNotFoundError(f"no gap values: {c.get('gaps_file')!r} doesn't exist. We didn't find them in the paper; run "
                                    "`python -m adapters.bahadori2023_panels calibrate` first, or give `gaps`")
        import yaml
        cand = yaml.safe_load(path.read_text())["candidates"][int(c.get("candidate", 0))]
        c["gaps"], c["dbs_scale"] = cand["gaps"], cand["dbs_scale"]
    return c


# ---------------------------------------------------------------- bahadori-baseline
def baseline(config: dict, seed: int) -> dict:
    config = resolve(config)

    def one(s):
        r = {st: simulate(config, st, _off(config), s) for st in ("normal", "pd")}
        row = {f"{st}_{p}_rate": r[st][f"{p}_rate"] for st in r for p in ("stn", "gpe", "gpi")}
        for p in ("stn", "gpe", "gpi"):
            row[f"pd_{p}_peak"] = r["pd"][f"{p}_peak"]
            row[f"{p}_beta_normal_over_pd"] = r["normal"][f"{p}_beta"] / r["pd"][f"{p}_beta"]
        return row | {f"{st}_R": r[st]["R"] for st in r}

    return _summary(_each(config, seed, one))


# ---------------------------------------------------------------- bahadori-dbs
def _target(config: dict, seed: int, **kw) -> float:
    """§2.5: the largest beta ARV of the normal state (same seed, same length)."""
    return float(simulate(config, "normal", _off(config), seed, **kw)["arv"].max())


def _compare(on: dict, off: dict, cdbs: dict, name: str) -> dict:
    e = on["energy"] / cdbs["energy"]
    eta, eta_s = efficiency(off["arv"], on["arv"], e)
    row = {"energy_pct": 100 * e, "reliability": 100 * (on["R"] - off["R"]), "eta": eta, "eta_suppression": eta_s,
           "stn_rate": on["stn_rate"], "gpe_rate": on["gpe_rate"], "gpi_rate": on["gpi_rate"]}
    row |= {f"{p}_beta": on[f"{p}_beta"] / off[f"{p}_beta"] for p in ("stn", "gpe", "gpi")}
    return {f"{name}_{k}": v for k, v in row.items()}


def dbs(config: dict, seed: int) -> dict:
    config = resolve(config)

    def one(s):
        target = _target(config, s)
        off = simulate(config, "pd", _off(config), s)
        ts = float(config.get("ts_ms", 50.0))
        cd = simulate(config, "pd", bahadori2023_cdbs(ts_ms=ts), s)
        ad = simulate(config, "pd", bahadori2023_adbs(NEED, target, ts_ms=ts, amplitude=config.get("amplitude", "u")), s)
        row = {"target": target} | _compare(cd, off, cd, "cdbs") | _compare(ad, off, cd, "adbs")
        return row

    out = _summary(_each(config, seed, one))
    v = dict(zip(out["features"]["x"], out["features"]["y"]))
    out["derived"] = _table({
        "eta_ratio": v["adbs_eta"] / v["cdbs_eta"],
        "reliability_gap": v["adbs_reliability"] - v["cdbs_reliability"],
        "stn_beta_cdbs_minus_adbs": v["cdbs_stn_beta"] - v["adbs_stn_beta"],
        "gpe_beta_adbs_minus_cdbs": v["adbs_gpe_beta"] - v["cdbs_gpe_beta"]})
    return out


# ---------------------------------------------------------------- bahadori-frequency
def frequency(config: dict, seed: int) -> dict:
    config = resolve(config)
    freqs = [float(f) for f in config["freqs_hz"]]

    def one(s):
        target = _target(config, s)
        off = simulate(config, "pd", _off(config), s)
        ts, how = float(config.get("ts_ms", 50.0)), config.get("amplitude", "u")
        cd = simulate(config, "pd", bahadori2023_cdbs(ts_ms=ts), s)
        row = {}
        for f in freqs:
            on = simulate(config, "pd", bahadori2023_adbs(NEED, target, frequency_hz=f, ts_ms=ts, amplitude=how), s)
            row |= _compare(on, off, cd, f"f{f:g}")
        return row

    out = _summary(_each(config, seed, one))
    v = dict(zip(out["features"]["x"], out["features"]["y"]))
    col = {k: [v[f"f{f:g}_{k}"] for f in freqs] for k in ("energy_pct", "reliability", "eta")}
    slope = float(np.corrcoef(np.argsort(np.argsort(freqs)), np.argsort(np.argsort(col["energy_pct"])))[0, 1])
    out["derived"] = _table({"energy_rank_corr": slope, "best_reliability_hz": freqs[int(np.argmax(col["reliability"]))],
                             "best_eta_hz": freqs[int(np.argmax(col["eta"]))]})
    return out


# ---------------------------------------------------------------- the search for the missing values
# Ours, wide on purpose: rates in 1/ms are drawn log-uniformly, the rest uniformly.
BOUNDS = {"a_stn": (0.1, 10.0), "b_stn": (0.02, 2.0), "a_gp": (0.1, 10.0), "b_gp": (0.02, 2.0),
          "a_msn": (0.1, 10.0), "b_msn": (0.02, 2.0), "e_exc": (-20.0, 20.0), "e_inh": (-100.0, -65.0),
          "i_ctx": (0.0, 60.0)}
# 5 apart from 35 to 100 (changed dec 25 2026, before any scale was tried): our lone STN cell follows 130 Hz only
# in a narrow window near 40-60, which a coarser list steps over
DBS_SCALES = (1.0, 3.0, 10.0, 30.0, *(float(x) for x in range(35, 101, 5)), 300.0)
MISS_CAP = 25.0


def loss(normal: dict, pd: dict) -> float:
    """Sum of squared misses, each in units of its own tolerance and capped: six rates (10%), three PD
    peaks (3 Hz), and normal STN beta above half of PD's (a factor of 2)."""
    miss = [np.log(max(r[f"{p}_rate"], 1e-3) / RATES[st][p]) / np.log(1.1)
            for st, r in (("normal", normal), ("pd", pd)) for p in ("stn", "gpe", "gpi")]
    miss += [(pd[f"{p}_peak"] - PEAK_HZ) / 3.0 for p in ("stn", "gpe", "gpi")]
    miss.append(max(0.0, np.log2(max(normal["stn_beta"], 1e-300) / max(pd["stn_beta"], 1e-300) / 0.5)))
    return float(np.sum(np.minimum(np.square(miss), MISS_CAP)))


def to_gaps(u: np.ndarray) -> dict:
    """A point of the unit cube as gap values."""
    out = {}
    for x, k in zip(np.clip(u, 0.0, 1.0), GAP_NAMES):
        lo, hi = BOUNDS[k]
        out[k] = float(lo * (hi / lo) ** x if k[1] == "_" and k[0] in "ab" else lo + (hi - lo) * x)
    return out


FAILED = (FloatingPointError, ZeroDivisionError)      # what the plant raises when gap values make it blow up


class _Log:
    """Finished values, one JSON line each, after a header naming the search they belong to."""

    def __init__(self, path: Path | None, search: dict, total: int, progress):
        self.path, self.total, self.progress = path, total, progress
        self.lock, self.seen = threading.Lock(), {}
        self.n = 0
        if path is None:
            return
        header = {"search": search}
        lines = path.read_text().splitlines(keepends=True) if path.exists() else []
        good = [ln for ln in lines if ln.endswith("\n")]      # a line cut off mid-write is dropped
        if good and json.loads(good[0]) != json.loads(json.dumps(header)):
            raise ValueError(f"{path} belongs to another search")
        self.seen = {r["id"]: r for r in map(json.loads, good[1:])}
        path.write_text("".join(good) or json.dumps(header) + "\n")

    def once(self, key: str, gaps: dict, fn, if_failed=None):
        """`fn()`, or the logged value if `key` was finished before with the same gap values. If the plant
        blows up the value is `if_failed`, and the log line says why under `skipped`."""
        r = self.seen.get(key)
        if r is not None and r["gaps"] != gaps:
            raise ValueError(f"{self.path}: {key} was logged for other gap values")
        if r is None:
            try:
                r = {"id": key, "value": fn(), "gaps": gaps}
            except FAILED as e:
                r = {"id": key, "value": if_failed, "gaps": gaps, "skipped": repr(e)}
        with self.lock:
            if self.path is not None and key not in self.seen:
                with self.path.open("a") as f:
                    f.write(json.dumps(r) + "\n")
            self.n += 1
            if self.progress:
                self.progress(self.n, self.total)
        return r["value"]


def write_progress(n: int, total: int) -> None:
    """"n/total" to scruff's progress file, if this runs under scruff."""
    if path := os.environ.get("SCRUFF_PROGRESS"):
        Path(path).write_text(f"{n}/{total}\n")


def calibrate(*, n_random: int, n_rounds: int, n_per_round: int, n_keep: int, run_s: float, transient_ms: float,
              seed: int, workers: int, simulate_fn=simulate, log_path: Path | None = None, progress=None) -> dict:
    """A random draw, then rounds of Gaussian steps (sd 0.1, halving each round) around the `n_keep` best.
    Fixed budget, no early stop, no second try.

    `log_path` keeps every finished value, so a search that was cut off picks up where it was: the draws
    repeat from the seed and finished ones are read back. `progress(n, total)` is called as they finish.
    """
    rng = np.random.default_rng([2023, seed])
    base = {"run_s": run_s, "transient_ms": transient_ms}
    search = {"n_random": n_random, "n_rounds": n_rounds, "n_per_round": n_per_round, "n_keep": n_keep, "run_s": run_s,
              "transient_ms": transient_ms, "seed": seed, "bounds": {k: list(v) for k, v in BOUNDS.items()}}
    log = _Log(log_path, search, n_random + n_rounds * n_per_round + n_keep, progress)

    def score(u):
        c = {**base, "gaps": to_gaps(u)}
        return loss(*(simulate_fn(c, st, _off(c), seed) for st in ("normal", "pd")))

    done: list[tuple[float, np.ndarray]] = []
    with ThreadPoolExecutor(workers) as pool:
        def batch(points):
            ids = range(len(done), len(done) + len(points))
            done.extend(zip(pool.map(lambda i, u: log.once(f"candidate {i}", to_gaps(u), lambda: score(u), 10 * MISS_CAP), ids, points), points))
            done.sort(key=lambda r: r[0])
            _log(f"{len(done)} candidates, best losses {[round(d[0], 2) for d in done[:n_keep]]}")

        batch(list(rng.random((n_random, len(GAP_NAMES)))))
        for r in range(n_rounds):
            keep = [u for _, u in done[:n_keep]]
            batch([np.clip(keep[i % len(keep)] + rng.normal(0, 0.1 / 2 ** r, len(GAP_NAMES)), 0, 1)
                   for i in range(n_per_round)])

        def scale(u):
            """The smallest `dbs_scale` whose cDBS puts the STN within 10% of 130 Hz (None if none does)."""
            for x in DBS_SCALES:
                c = {**base, "gaps": to_gaps(u), "dbs_scale": x}
                try:
                    rate = simulate_fn(c, "pd", bahadori2023_cdbs(), seed)["stn_rate"]
                except FAILED as e:
                    _log(f"scale {x:g} skipped: {e!r}")
                    continue
                if abs(rate / CDBS_HZ - 1) <= 0.1:
                    return x
            return None

        best = done[:n_keep]
        scales = list(pool.map(lambda i: log.once(f"scale {i}", to_gaps(best[i][1]), lambda: scale(best[i][1])), range(len(best))))
    return {"candidates": [{"loss": float(l), "gaps": to_gaps(u), "dbs_scale": x} for (l, u), x in zip(best, scales)],
            "search": search, "dbs_scales": list(DBS_SCALES)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="adapters.bahadori2023_panels")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="search for the values we didn't find in the paper")
    for name, v in (("random", 240), ("rounds", 4), ("per-round", 40), ("keep", 3), ("seed", 9000), ("workers", 4)):
        c.add_argument(f"--{name}", type=int, default=v)
    c.add_argument("--run-s", type=float, default=2.0)
    c.add_argument("--transient-ms", type=float, default=500.0)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--log", type=Path, help="every value as it finishes; a rerun with the same log resumes")
    c.add_argument("--progress-total", type=int, help="count progress out of this many (when more work follows)")
    a = ap.parse_args(argv)
    if a.out.exists():
        ap.error(f"{a.out} exists; the search runs once")
    import yaml
    r = calibrate(n_random=a.random, n_rounds=a.rounds, n_per_round=a.per_round, n_keep=a.keep, run_s=a.run_s,
                  transient_ms=a.transient_ms, seed=a.seed, workers=a.workers, log_path=a.log,
                  progress=lambda n, total: write_progress(n, a.progress_total or total))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".tmp")
    tmp.write_text(yaml.safe_dump(r, sort_keys=False))
    tmp.replace(a.out)
    _log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
