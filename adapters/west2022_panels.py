"""pawtrace panel entries for West et al. 2022 (`fn(config, seed) -> series`).

west2022-calibrate   search for the two values we didn't find (one common slope R, noise SD sigma)
west2022-states      the five network states (Fig. 2-3): beta power, peaks, STN/M2 phase
west2022-arc         stimulation at 12 phases, plus the fixed-phase and playback controls (Fig. 4, S3)
west2022-recovery    state fingerprints against stimulated ones (Fig. 5D-F)
west2022-phase       the on-line phase estimate against the Hilbert phase (S4 Appendix)

Only west2022-calibrate and west2022-phase have been run. The others need `R` and `sigma`, which we didn't
find in the paper: a config that leaves them out is refused.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from adapters.interface import StimCommand
from adapters.pairing import Adapter
from controllers.parkinsons.west2022 import (
    BURST_S,
    PHASES_RAD,
    PhaseLocked,
    Playback,
    envelope_threshold,
    sense,
)
from plants.parkinsons.west2022 import WestPlant
from plants.parkinsons.west2022.analysis import (
    BROAD_BETA_HZ,
    analytic,
    band_power,
    bursts,
    epoch_spectrum,
    fingerprint,
    mean_angle_deg,
    peak_hz,
    plv,
    pooled_r2,
    welch,
)
from plants.parkinsons.west2022.params import BETA1_HZ, BETA2_HZ, SOURCES, STATES

RATE_HZ = 1000.0
MODEL_KEYS = ("R", "sigma", "h_ms", "column", "sigmoid", "noise", "stim_site", "stim_scaling")
# Angles printed in the Results and the captions of Fig. 4 and 5, degrees. The gates score the
# distance from them, which averages over seeds without a jump at 360.
PRINTED_DEG = {"stn_b1_max": 330, "stn_b1_min": 150, "spectra_hd_down_max": 330, "spectra_hd_up_max": 150,
               "plv_ps_down_max": 90, "plv_ps_up_min": 90, "ps_up_phase": 203, "hd_down_phase": 172}
M2, STN = SOURCES.index("m2"), SOURCES.index("stn")


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


def _off_printed(feats: dict) -> dict:
    """Distance (0-180 degrees) of each `<name>_deg` feature from its printed angle, where there is one."""
    return {f"{n}_off_deg": abs((feats[f"{n}_deg"] - deg + 180) % 360 - 180)
            for n, deg in PRINTED_DEG.items() if f"{n}_deg" in feats}


def _curve(x, y) -> dict:
    return {"x": [float(v) for v in x], "y": [float(v) for v in y], "kind": "curve"}


def _plant(config: dict, seed: int, **kw) -> WestPlant:
    return WestPlant({k: config[k] for k in MODEL_KEYS if k in config} | kw, seed)


def _record(plant: WestPlant, seconds: float) -> np.ndarray:
    plant.reset()
    values = plant.step(seconds, StimCommand()).observation.values
    return np.column_stack([values[f"{s}_v"] for s in SOURCES])


def _beta(x: np.ndarray, band=BROAD_BETA_HZ) -> np.ndarray:
    return band_power(*welch(x, RATE_HZ), band)


# ---------------------------------------------------------------- west2022-calibrate
def calibrate(config: dict, seed: int) -> dict:
    """Every (R, sigma) on the grid: the STN beta power PS-Up and HD-Up evoke over the fitted model, and
    the loss |log2(ratio / 2)| summed over the two, infinite unless the fitted STN peak is in beta 1."""
    seconds, rows = float(config["seconds"]), []
    for R in config["R_grid"]:
        for sigma in config["sigma_grid"]:
            try:
                x = {s: _record(_plant(config, seed, R=R, sigma=sigma, state=s), seconds)
                     for s in ("fitted", "ps_up", "hd_up")}
            except FloatingPointError:
                rows.append((R, sigma, np.nan, np.nan, np.nan, np.inf))
                continue
            peak = peak_hz(*welch(x["fitted"], RATE_HZ))[STN]
            ps, hd = (_beta(x[s])[STN] / _beta(x["fitted"])[STN] for s in ("ps_up", "hd_up"))
            loss = abs(np.log2(ps / 2)) + abs(np.log2(hd / 2)) if BETA1_HZ[0] <= peak <= BETA1_HZ[1] else np.inf
            rows.append((R, sigma, peak, ps, hd, loss))
            _log(f"R {R:g} sigma {sigma:g}: STN peak {peak:g} Hz, PS-Up x{ps:.2f}, HD-Up x{hd:.2f}, loss {loss:.2f}")
    rows = np.array(rows, float)
    best = rows[np.argmin(rows[:, 5])]
    found = np.isfinite(best[5])
    names = ("R", "sigma", "stn_peak_hz", "ps_up_ratio", "hd_up_ratio", "loss")
    # JSON has no infinity: a rejected point's loss is written as 99
    out = {n: _curve(range(len(rows)), np.nan_to_num(rows[:, i], nan=-1, posinf=99)) for i, n in enumerate(names)}
    out["features"] = _table({f"best_{n}": v if found else -1 for n, v in zip(names, best)} | {"found": found})
    return out


# ---------------------------------------------------------------- west2022-states
def states(config: dict, seed: int) -> dict:
    seconds, out, feats = float(config["seconds"]), {}, {}
    power = {}
    for name in STATES:
        x = _record(_plant(config, seed, state=name), seconds)
        f, p = welch(x, RATE_HZ)
        out[f"stn_psd_{name}"], out[f"m2_psd_{name}"] = _curve(f[2:49], p[2:49, STN]), _curve(f[2:49], p[2:49, M2])
        peak = peak_hz(f, p)
        power[name] = {b: band_power(f, p, band) for b, band in
                       (("beta", BROAD_BETA_HZ), ("b1", BETA1_HZ), ("b2", BETA2_HZ))}
        z = analytic(x, RATE_HZ, BETA1_HZ)
        ep = bursts(np.abs(z[:, STN]), RATE_HZ, BETA1_HZ)
        feats |= {f"{name}_stn_peak_hz": peak[STN], f"{name}_m2_peak_hz": peak[M2],
                  f"{name}_phase_deg": mean_angle_deg(z[:, M2], z[:, STN], ep), f"{name}_n_bursts": len(ep)}
        _log(f"{name}: STN peak {peak[STN]:g} Hz, {len(ep)} bursts")
    for name in STATES:
        for b in ("beta", "b1", "b2"):
            for site, i in (("stn", STN), ("m2", M2)):
                feats[f"{name}_{site}_{b}_ratio"] = power[name][b][i] / power["fitted"][b][i]
    feats["fitted_stn_b1_over_b2"] = power["fitted"]["b1"][STN] / power["fitted"]["b2"][STN]
    return out | {"features": _table(feats | _off_printed(feats))}


# ---------------------------------------------------------------- stimulation
def _stimulate(config: dict, seed: int, controller) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """One closed-loop run on the baseline's noise: the record, and its complete stimulated epochs."""
    trace = Adapter(controller, _plant(config, seed)).run(float(config["seconds"]), seed)
    x = np.column_stack([trace.signal(f"{s}_v") for s in SOURCES])
    n = round(BURST_S * RATE_HZ)
    starts = [round(b * RATE_HZ) for b in getattr(controller, "bursts", ())]
    return x, [(s, s + n) for s in starts if s + n <= len(x)]


def _controller(config: dict, threshold: float, shift: float, amplitude: float, policy="phase_locked") -> PhaseLocked:
    return PhaseLocked(shift_rad=shift, amplitude=amplitude, threshold=threshold, policy=policy,
                       signal=config.get("sense", "stn_v"))


def _sweep(config: dict, seed: int):
    """Baseline threshold, the unstimulated epochs the same gate picks, and a run per phase."""
    base = _record(_plant(config, seed), float(config["seconds"]))
    site = SOURCES.index(config.get("sense", "stn_v").removesuffix("_v"))
    thr = envelope_threshold(base[:, site], RATE_HZ)
    sham = _stimulate(config, seed, _controller(config, thr, 0.0, 0.0))
    runs = []
    for shift in PHASES_RAD[::int(config.get("phase_stride", 1))]:
        c = _controller(config, thr, shift, float(config["amplitude"]))
        runs.append((np.degrees(shift), *_stimulate(config, seed, c), c))
        _log(f"phase {np.degrees(shift):.0f} deg: {len(runs[-1][2])} epochs")
    return thr, sham, runs


def arc(config: dict, seed: int) -> dict:
    thr, (x0, ep0), runs = _sweep(config, seed)
    bands = {"b1": BETA1_HZ, "b2": BETA2_HZ}

    def powers(x, epochs):
        f, p = epoch_spectrum(x, RATE_HZ, epochs)
        return {b: band_power(f, p, band) for b, band in bands.items()}

    ref = powers(x0, ep0)
    change = [{b: 100 * (v / ref[b] - 1) for b, v in powers(x, ep).items()} for _, x, ep, _ in runs]
    deg = [d for d, *_ in runs]
    out, feats = {}, {"threshold": thr, "n_epochs_baseline": len(ep0)}
    for site, i in (("stn", STN), ("m2", M2)):
        for b in bands:
            y = np.array([c[b][i] for c in change])
            out[f"arc_{site}_{b}"] = _curve(deg, y)
            feats |= {f"{site}_{b}_max": y.max(), f"{site}_{b}_min": y.min(),
                      f"{site}_{b}_max_deg": deg[y.argmax()], f"{site}_{b}_min_deg": deg[y.argmin()]}
    low = int(np.argmin([c["b1"][STN] for c in change]))
    fixed = _controller(config, thr, 0.0, float(config["amplitude"]), "fixed_phase")
    x, ep = _stimulate(config, seed, fixed)
    feats["fixed_phase_stn_b1"] = 100 * (powers(x, ep)["b1"][STN] / ref["b1"][STN] - 1)
    # playback: the best suppressing run's commands on another noise seed, against that seed unstimulated
    other, locked = seed + int(config["playback_seed_offset"]), runs[low][3]
    x, _ = _stimulate(config, other, Playback(locked.commands, locked.needs))
    y = _record(_plant(config, other), float(config["seconds"]))
    feats["playback_stn_b1"] = 100 * (powers(x, runs[low][2])["b1"][STN] / powers(y, runs[low][2])["b1"][STN] - 1)
    return out | {"features": _table(feats | _off_printed(feats))}


# ---------------------------------------------------------------- west2022-recovery
def recovery(config: dict, seed: int) -> dict:
    prints = {}
    for name in ("ps_up", "ps_down", "hd_up", "hd_down"):
        x = _record(_plant(config, seed, state=name), float(config["seconds"]))
        env = np.abs(analytic(x[:, STN], RATE_HZ, BETA1_HZ))
        prints[name] = fingerprint(x, RATE_HZ, bursts(env, RATE_HZ, BETA1_HZ))
    _, _, runs = _sweep(config, seed)
    stim = [fingerprint(x, RATE_HZ, ep) for _, x, ep, _ in runs]
    deg, out, feats = [d for d, *_ in runs], {}, {}
    for name, fp in prints.items():
        for kind, pick in (("spectra", slice(0, 1)), ("plv", slice(1, 2)), ("both", slice(0, 2))):
            r2 = np.array([pooled_r2(fp[pick], s[pick]) for s in stim])
            out[f"r2_{kind}_{name}"] = _curve(deg, r2)
            feats |= {f"{kind}_{name}_max": r2.max(), f"{kind}_{name}_max_deg": deg[r2.argmax()],
                      f"{kind}_{name}_min": r2.min(), f"{kind}_{name}_min_deg": deg[r2.argmin()]}
    return out | {"features": _table(feats | _off_printed(feats))}


# ---------------------------------------------------------------- west2022-phase
def online_phase(x: np.ndarray, update_ms: int) -> np.ndarray:
    """The controller's phase estimate at every sample after the first 3 s: renewed each update from the
    past 3 s, run on at 18 Hz in between."""
    n = round(3 * RATE_HZ)
    out, ramp = np.empty(len(x) - n), 2 * np.pi * 18.0 * np.arange(update_ms) / RATE_HZ
    for k in range(n, len(x), update_ms):
        _, phase = sense(x[k - n:k], RATE_HZ)
        m = min(update_ms, len(x) - k)
        # sample k is one step after the window's last
        out[k - n:k - n + m] = (phase or 0.0) + 2 * np.pi * 18.0 / RATE_HZ + ramp[:m]
    return out


def phase_plv(x: np.ndarray, update_ms: int) -> tuple[float, float]:
    """(PLV on everything, PLV where the envelope is above its median) against the Hilbert phase."""
    z = analytic(x, RATE_HZ, BETA1_HZ)[round(3 * RATE_HZ):]
    est, high = online_phase(x, update_ms), np.abs(z) > np.median(np.abs(z))
    return plv(est, np.angle(z)), plv(est[high], np.angle(z)[high])


def phase(config: dict, seed: int) -> dict:
    """S4 Appendix table. We didn't find the sinusoid's noise level, so bisection sets it on one entry (25 ms,
    whole record), and the other three sinusoid entries are the check."""
    n = round(float(config["seconds"]) * RATE_HZ)
    rng = np.random.default_rng(seed)
    clean, noise = np.sqrt(2) * np.sin(2 * np.pi * 18.0 * np.arange(n) / RATE_HZ), rng.standard_normal(n)
    lo, hi = -40.0, 20.0
    for _ in range(int(config["bisections"])):
        mid = 0.5 * (lo + hi)
        got, _ = phase_plv(clean + noise * 10 ** (-mid / 20), 25)
        lo, hi = (mid, hi) if got < float(config["match_plv"]) else (lo, mid)
    snr = 0.5 * (lo + hi)
    feats = {"snr_db": snr}
    records = {"sine": clean + noise * 10 ** (-snr / 20)}
    if config.get("R") is not None:
        records["model"] = _record(_plant(config, seed), float(config["seconds"]))[:, STN]
    for name, x in records.items():
        for ms in (5, 25):
            feats[f"{name}_{ms}_all"], feats[f"{name}_{ms}_high"] = phase_plv(x, ms)
    return {"features": _table(feats)}
