"""pawtrace panel entries for Ahmadi et al. 2026 (`fn(config, seed) -> series`).

ahmadi2026-baseline  Fig. 2: rhythm, synchrony and regularity without pulses
ahmadi2026-single    Figs. 3 to 5: one pulse at each phase
ahmadi2026-repeated  Figs. 6, 7: ten pulses, one per cycle, at phase 0.5

A seed stands for `networks` random networks (the paper has five; we didn't find their seeds in it). A pulsed run starts
from a copy of its baseline and sees the same noise. How a phase is found is ours: we found the phase's definition in the
paper, not how its peaks are picked. Peaks come from `analysis.Peaks`; the pulse starts `phase` cycles after a peak of the
unpulsed run; for repeated pulses, the run so far is continued without the next pulse, its next peak is read, and the run
is redone with the pulse in place.
Config: `spike_at`, `noise_step_ms`, `start` (params.Readings); `smooth_ms`, `apart` (Peaks); `cycle` (`local`: the
interval that follows the peak in the unpulsed run, `mean`: the mean interval); `networks`, `starts` (peaks used as a
starting point per network). Threads: the environment variable SCRUFF_WIDTH, set by our job queue; one without it.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import spearmanr

from plants.parkinsons.ahmadi2026 import Network, Readings, Wiring
from plants.parkinsons.ahmadi2026 import analysis as a
from plants.parkinsons.ahmadi2026 import params as p

WINDOW_MS = p.TOTAL_MS - p.TRANSIENT_MS
SEGMENT_MS = 512  # ours: we found the overlap in the paper, not the length
PHASES = tuple(round(0.1 * k, 1) for k in range(10))  # ours; holds the printed 0.5, 0.7 and 0.9
SINGLE_PA = (50.0, 100.0, 150.0, 225.0, 250.0)  # the printed ends and the printed 225; the rest ours
REPEATED_PA = (60.0, 150.0, 250.0)  # Fig. 7 caption
N_PULSES, TARGET_PHASE = 10, 0.5  # Sec. 3.4
START_SPACING = 3  # peaks between two starting points, ours


def _table(d: dict[str, float]) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _per_network(x: np.ndarray, config: dict) -> np.ndarray:
    """Mean over the starting points of each network; the first axis of `x` runs over networks, then starting points."""
    return x.reshape(config["networks"], config["starts"], *x.shape[1:]).mean(axis=1)


def _z(x: np.ndarray) -> np.ndarray:
    """Mean over networks (first axis) in units of its standard error. NaN when nothing differs, so no effect passes no gate."""
    error = x.std(axis=0, ddof=1) / np.sqrt(len(x))
    return np.divide(x.mean(axis=0), error, out=np.full(x.shape[1:], np.nan), where=error > 0)


def _curve(x, y) -> dict:
    return {"x": np.asarray(x, dtype=float).tolist(), "y": np.asarray(y, dtype=float).tolist(), "kind": "curve"}


def _readings(config: dict) -> tuple[Readings, a.Peaks]:
    if config["cycle"] not in ("local", "mean"):
        raise ValueError(f"unknown cycle {config['cycle']!r}")
    return Readings(config["spike_at"], config["noise_step_ms"], config["start"]), a.Peaks(config["smooth_ms"], config["apart"])


def _map(fn, items) -> list:
    """`fn` over `items` on SCRUFF_WIDTH threads; the integration releases the interpreter lock."""
    with ThreadPoolExecutor(int(os.environ.get("SCRUFF_WIDTH") or 1)) as pool:
        return list(pool.map(fn, items))


def _settled(config: dict, seed: int) -> list[Network]:
    """The networks of this seed at the end of the transient."""
    readings, _ = _readings(config)

    def one(k):
        net = Network(Wiring(k), k, readings=readings)
        net.advance(p.TRANSIENT_MS * p.STEPS_PER_MS)
        return net

    return _map(one, range(seed * config["networks"], (seed + 1) * config["networks"]))


def _pulsed(net: Network, onsets_ms: list[float], amplitude: float) -> np.ndarray:
    """Whole-network spike counts per ms over the analysis window, with pulses at `onsets_ms`. `net` isn't changed."""
    stim = np.zeros(WINDOW_MS * p.STEPS_PER_MS)
    for at in onsets_ms:
        k = round(at * p.STEPS_PER_MS)
        stim[k: k + round(p.PULSE_MS * p.STEPS_PER_MS)] = amplitude
    return a.counts(net.copy().advance(len(stim), stim), WINDOW_MS, (0, net.wiring.n))


# ---------------------------------------------------------------- Fig. 2


def baseline(config: dict, seed: int) -> dict:
    def one(net):
        w = net.wiring
        spikes = net.copy().advance(WINDOW_MS * p.STEPS_PER_MS)
        every, exc, inh = (a.counts(spikes, WINDOW_MS, g) for g in ((0, w.n), (0, w.n_e), (w.n_e, w.n)))
        cv = a.isi_cv(spikes, w.n)
        return {"freq": a.peak_hz(every, SEGMENT_MS), "freq_256": a.peak_hz(every, 256), "freq_whole": a.peak_hz(every, WINDOW_MS),
                "pff": a.pff(every), "pff_exc": a.pff(exc), "pff_inh": a.pff(inh),
                "pff_percent": a.pff(100.0 * every / w.n), "pff_exc_percent": a.pff(100.0 * exc / w.n_e),
                "regular_share": float(np.mean(cv < 0.2)), "cv_mean": float(np.nanmean(cv)) if (cv >= 0).any() else np.nan,
                "rate_exc": exc.sum() / w.n_e / (WINDOW_MS / 1000.0), "rate_inh": inh.sum() / w.n_i / (WINDOW_MS / 1000.0)}

    rows = _map(one, _settled(config, seed))
    f = {f"{k}_{name}": fn([r[k] for r in rows]) for k in rows[0]
         for name, fn in (("median", np.median), ("min", np.min), ("max", np.max))}
    return {"features": _table(f)}


# ---------------------------------------------------------------- Figs. 3 to 5


def _starts(net: Network, config: dict) -> list[dict]:
    """The unpulsed run's measures, once for each peak that pulses will be timed from."""
    _, peaks = _readings(config)
    quiet = _pulsed(net, [], 0.0)
    hz = a.peak_hz(quiet, SEGMENT_MS)
    guess = 1000.0 / hz if hz > 0 else float("nan")
    t, height = peaks.find(quiet, guess) if np.isfinite(guess) else (np.zeros(0), np.zeros(0))
    first = int(np.searchsorted(t, 4.0 * peaks.smooth_ms))  # skip a peak cut by the window's edge
    picks = [first + START_SPACING * k for k in range(config["starts"])]
    if len(t) < picks[-1] + N_PULSES + 2:
        raise ValueError(f"network {net.wiring.network_seed}: too few population peaks ({len(t)})")
    mean = float(np.diff(t).mean())
    return [{"net": net, "last": t[i], "height": height[i], "pff": a.pff(quiet),
             "cycle": t[i + 1] - t[i] if config["cycle"] == "local" else mean,
             "quiet_narc": a.narc(height[i], height[i + 1])} for i in picks]


def single(config: dict, seed: int) -> dict:
    _, peaks = _readings(config)
    starts = [s for group in _map(lambda n: _starts(n, config), _settled(config, seed)) for s in group]

    def one(job):
        s, amplitude, phase = job
        at = s["last"] + phase * s["cycle"]
        activity = _pulsed(s["net"], [at], amplitude)
        t, height = peaks.next(activity, s["cycle"], s["last"], at)
        return a.nprc(s["last"], t, s["cycle"]), a.narc(s["height"], height), a.pff(activity) - s["pff"]

    jobs = [(s, amp, ph) for s in starts for amp in SINGLE_PA for ph in PHASES]
    raw = np.array(_map(one, jobs)).reshape(len(starts), len(SINGLE_PA), len(PHASES), 3)
    nets = _per_network(raw, config)  # network x intensity x phase x measure; a missing peak stays NaN and fails its gates
    quiet = _per_network(np.array([s["quiet_narc"] for s in starts]), config)  # Eq. 5 between the same two peaks without a pulse
    prc, arc, dpff = np.moveaxis(nets.mean(axis=0), -1, 0)
    effect = nets[..., 1] - quiet[:, None, None]
    lowest = np.array(PHASES)[np.argmin(effect, axis=-1)] if np.isfinite(effect).all() else np.full(effect.shape[:2], np.nan)
    row, col = SINGLE_PA.index(225.0), {ph: i for i, ph in enumerate(PHASES)}
    strong = effect[:, row:].mean(axis=(0, 1))
    early, late = prc[:, [col[0.1], col[0.2], col[0.3]]].mean(axis=1), prc[:, [col[0.7], col[0.8], col[0.9]]].mean(axis=1)
    size, z = np.abs(prc).max(axis=1), _z(nets[:, row, :, 2])
    f = {"dpff_05": dpff[row, col[0.5]], "dpff_07": dpff[row, col[0.7]], "dpff_09": dpff[row, col[0.9]],
         "dpff_05_z": z[col[0.5]], "dpff_07_z": z[col[0.7]], "dpff_09_z": z[col[0.9]],
         "ineffective_ratio": abs(dpff[row, col[0.7]]) / max(min(abs(dpff[row, col[0.5]]), abs(dpff[row, col[0.9]])), 1e-12),
         "narc_min_share": float(np.mean((lowest >= 0.4) & (lowest <= 0.6))) if np.isfinite(lowest).all() else np.nan,
         "narc_min_weakest": effect.min(axis=-1).max(), "narc_start": strong[col[0.0]], "narc_end": strong[col[0.9]],
         "narc_quiet": quiet.mean(), "nprc_early": early.max(), "nprc_late": late.min(),
         "nprc_growth": size[-1] / size[0] if size[0] > 0 else np.nan}
    curves = {f"{name}_{amp:.0f}": _curve(PHASES, x[i]) for name, x in (("nprc", prc), ("narc", arc), ("dpff", dpff))
              for i, amp in enumerate(SINGLE_PA)}
    return curves | {"features": _table(f)}


# ---------------------------------------------------------------- Figs. 6, 7


def repeated(config: dict, seed: int) -> dict:
    _, peaks = _readings(config)
    starts = [s for group in _map(lambda n: _starts(n, config), _settled(config, seed)) for s in group]

    def one(job):
        s, amplitude = job
        onsets, last, out = [], s["last"], []
        for _ in range(N_PULSES):
            onsets.append(last + TARGET_PHASE * s["cycle"])
            activity = _pulsed(s["net"], onsets, amplitude)
            out.append(a.pff(activity) - s["pff"])
            last, _ = peaks.next(activity, s["cycle"], last, onsets[-1])
            if not last + TARGET_PHASE * s["cycle"] + p.PULSE_MS < WINDOW_MS:  # no peak left: the rest stays missing
                break
        return out + [np.nan] * (N_PULSES - len(out))

    jobs = [(s, amp) for amp in REPEATED_PA for s in starts]
    dpff = np.array(_map(one, jobs)).reshape(len(REPEATED_PA), len(starts), N_PULSES)
    mean, f, trend, number = dpff.mean(axis=1), {}, [], np.arange(1, N_PULSES + 1)
    for i, amp in enumerate(REPEATED_PA):
        nets = _per_network(dpff[i], config)
        f |= {f"after_1_{amp:.0f}": mean[i, 0], f"after_10_{amp:.0f}": mean[i, -1],
              f"after_10_z_{amp:.0f}": _z(nets[:, -1]), f"extra_z_{amp:.0f}": _z(nets[:, -1] - nets[:, 0])}
        trend.append(spearmanr(number, mean[i]).statistic if np.isfinite(mean[i]).all() and np.ptp(mean[i]) > 0 else np.nan)
    share = [float(np.mean(dpff[..., k] > 0)) if np.isfinite(dpff[..., k]).all() else np.nan for k in (0, -1)]
    f |= {"trend_weakest": np.max(trend), "positive_share_1": share[0], "positive_share_10": share[1],
          "positive_share_change": share[1] - share[0]}
    return {f"dpff_{amp:.0f}": _curve(range(1, N_PULSES + 1), mean[i]) for i, amp in enumerate(REPEATED_PA)} | {"features": _table(f)}
