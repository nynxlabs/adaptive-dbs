"""pawtrace panel entries for Sermon et al. 2024 (`fn(config, seed) -> series`).

sermon-fit         the fitted model at 130 Hz: the frequency decay of Eq. 7, clusters (§3.1, Fig. 2, S.1)
sermon-frequency   130, 150 and 180 Hz (§3.3, Fig. 4)
sermon-amplitude   I_fact 0.8, 1 and 1.1 (§3.4, Fig. 5)
sermon-bursts      10-pulse bursts each second after continuous DBS (§3.5, Fig. 6)
sermon-sessions    1200 s of on and off periods (§3.2, Fig. 3)
sermon-lowrate     3 and 20 Hz, and 20 Hz without depletion (S C.2, Fig. S.3)
sermon-variants    other coupling functions and natural frequencies (S D.1, F; Fig. S.4, S.5, S.9, S.10)
sermon-slice       two neurons under constant current (S E.2, Fig. S.8)
selfterm           not a panel, never scored: Eq. 1 with and without an oscillator's coupling to itself

How we measure: the ERNA frequency is the largest bin of a 100 ms Hamming
periodogram of Re Z, half overlapping, mean removed, zero-padded to 1024 samples (bins of 9.8 Hz).
`band` peaks search 240-400 Hz, as the paper's fit does (§2.5); `peak`s search everything above 5 Hz.
Amplitude is |Z|. "start" is 1-5 s after onset and "end" the last 10 s of stimulation. Off-stimulation
peaks come from 1 s windows, averaged.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import get_window

from adapters.pairing import Adapter
from controllers.parkinsons.sermon2024 import ScheduledDBS, burst_windows
from plants.parkinsons.sermon2024 import SETS, Network, SermonPlant
from plants.parkinsons.sermon2024.controlled import AMPLITUDE, DEFAULTS, DOMINANT, ERNA, RATE_HZ
from plants.parkinsons.sermon2024.model import RECORDED
from plants.parkinsons.sermon2024.params import DT_S, SLICE_CONSTANT_FACTOR

FIT_BAND = (240.0, 400.0)      # §2.5
ANY = (5.0, RATE_HZ / 2)
START_S, END_S = (1.0, 5.0), 10.0


def erna_target(t_s: np.ndarray) -> np.ndarray:
    """Eq. 7: the paper's estimate of a patient's ERNA frequency `t_s` after onset (130 Hz, 3 mA)."""
    return 260.0 + 80.0 * np.exp(-0.07 * np.asarray(t_s))


# ---------------------------------------------------------------- measures

def windows_psd(x: np.ndarray, window_s: float = 0.1, overlap: float = 0.5):
    """(window start times, frequencies, power per window and frequency)."""
    n = round(window_s * RATE_HZ)
    hop = round(n * (1 - overlap))
    seg = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    seg = seg - seg.mean(axis=1, keepdims=True)
    nfft = max(256, 2 ** int(np.ceil(np.log2(n))))
    p = np.abs(np.fft.rfft(seg * get_window("hamming", n), nfft)) ** 2
    return np.arange(len(seg)) * hop / RATE_HZ, np.fft.rfftfreq(nfft, 1 / RATE_HZ), p


def peak(f: np.ndarray, p: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    sel = (f >= band[0]) & (f <= band[1])
    return f[sel][np.argmax(p[..., sel], axis=-1)]


def off_peak(x: np.ndarray) -> float:
    _, f, p = windows_psd(x, 1.0)
    return float(peak(f, p.mean(axis=0), ANY))


def _cut(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return x[round(a * RATE_HZ):round(b * RATE_HZ)]


# ---------------------------------------------------------------- runs

def _plant(config: dict, **kw) -> SermonPlant:
    return SermonPlant({**{k: config[k] for k in DEFAULTS if k in config}, **kw})


def record(plant, controller, duration_s: float, seed: int, names=(ERNA, AMPLITUDE)) -> dict[str, np.ndarray]:
    """One run through the adapter, keeping only the signals in `names` (20 minutes is 12 million samples)."""
    loop = Adapter(controller, plant)
    loop.reset(seed)
    steps = [loop.step().observation.values for _ in range(round(duration_s / loop.period_s))]
    return {n: np.concatenate([s[n] for s in steps]) for n in names}


def _trials(config: dict, seed: int, one) -> list:
    """`one(trial_seed)` for each trial. Every condition of a panel uses the same trial seeds."""
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([2024, seed]).spawn(int(config["n_trials"]))]
    with ThreadPoolExecutor(int(config.get("workers", 1))) as pool:
        return list(pool.map(one, seeds))


def on_off(config: dict, seed: int, frequency_hz: float = 130.0, amplitude: float = 1.0, **plant) -> dict:
    """`off_s` without stimulation, then `on_s` with it: every trial's peaks and summary numbers."""
    off, on = float(config["off_s"]), float(config["on_s"])

    def one(s):
        ctl = ScheduledDBS([(off, off + on)], frequency_hz, amplitude, control_period_s=0.1)
        r = record(_plant(config, **plant), ctl, off + on, s, (ERNA, AMPLITUDE, DOMINANT))
        t, f, p = windows_psd(_cut(r[ERNA], off, off + on))
        t = t + 0.05
        first, last = (t >= START_S[0]) & (t < START_S[1]), t >= on - END_S
        band, anyf = peak(f, p, FIT_BAND), peak(f, p, ANY)
        settled = _cut(r[AMPLITUDE], off / 2, off)
        amp = r[AMPLITUDE][round(off * RATE_HZ):]
        dom = r[DOMINANT][round(off * RATE_HZ):]
        row = {"start_hz": band[first].mean(), "end_hz": band[last].mean(),
               "start_any_hz": anyf[first].mean(), "end_any_hz": anyf[last].mean(),
               "off_hz": off_peak(_cut(r[ERNA], off / 2, off)),
               "off_amplitude": settled.mean(), "off_amplitude_max": settled.max(),
               "on_amplitude": amp.mean(), "start_amplitude": _cut(amp, *START_S).mean(),
               "end_amplitude": _cut(amp, on - END_S, on).mean(),
               "windows_at_390": float(np.sum(np.abs(band[t < 20] - 390.0) < 5))}
        # S B.1's windows: 5-10 s after onset, and the last 5 s but one
        for name, a, b in (("early", 5, 10), ("late", on - 6, on - 1)):
            near = _cut(dom, a, b).mean()
            row[f"cluster_ratio_{name}"] = near / max(1 - near, 1e-9)
        sec = np.floor(t).astype(int)
        curve = np.bincount(sec, band) / np.bincount(sec)
        ampl = amp[: len(amp) // RATE_HZ * RATE_HZ].reshape(-1, RATE_HZ).mean(axis=1)
        return row, curve, ampl

    rows, curves, ampls = zip(*_trials(config, seed, one))
    return {"rows": rows, "curves": np.array(curves), "amplitudes": np.array(ampls)}


def _table(d: dict) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _curve(y: np.ndarray) -> dict:
    return {"x": (np.arange(len(y)) + 0.5).tolist(), "y": [float(v) for v in y]}


def _mean(rows) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def _several(runs: dict[str, dict]) -> tuple[dict, dict]:
    """(features, sd) of several conditions, each number prefixed by its condition."""
    mean = {f"{c}_{k}": v for c, r in runs.items() for k, v in _mean(r["rows"]).items()}
    sd = {f"{c}_{k}": float(np.std([x[k] for x in r["rows"]])) for c, r in runs.items() for k in r["rows"][0]}
    return mean, sd


# ---------------------------------------------------------------- panels

def fit(config: dict, seed: int) -> dict:
    r = on_off(config, seed)
    curve = r["curves"].mean(axis=0)
    t = np.arange(len(curve)) + 0.5
    f, sd = _several({"on": r})
    f, sd = ({k.removeprefix("on_"): v for k, v in d.items()} for d in (f, sd))
    f["mean_abs_error_hz"] = float(np.mean(np.abs(curve - erna_target(t))))
    f["drop_hz"] = f["start_hz"] - f["end_hz"]
    f["amplitude_on_over_off"] = f["on_amplitude"] / f["off_amplitude"]
    f["cluster_ratio_fall"] = f["cluster_ratio_early"] - f["cluster_ratio_late"]
    return {"features": _table(f), "sd": _table(sd), "frequency": _curve(curve),
            "amplitude": _curve(r["amplitudes"].mean(axis=0))}


def frequency(config: dict, seed: int) -> dict:
    rates = [float(x) for x in config["rates_hz"]]
    runs = {f"{x:g}hz": on_off(config, seed, frequency_hz=x) for x in rates}
    f, sd = _several(runs)
    top = max(runs, key=lambda c: float(c[:-2]))
    rest = [c for c in runs if c != top]
    d = {"end_130_minus_180_hz": f["130hz_end_hz"] - f["180hz_end_hz"],
         "smallest_drop_hz": min(f[f"{c}_start_hz"] - f[f"{c}_end_hz"] for c in runs),
         "start_amplitude_180_above_rest": f[f"{top}_start_amplitude"] - max(f[f"{c}_start_amplitude"] for c in rest),
         "end_amplitude_180_below_rest": min(f[f"{c}_end_amplitude"] for c in rest) - f[f"{top}_end_amplitude"]}
    return {"features": _table(f), "sd": _table(sd), "derived": _table(d)} | {
        f"frequency_{c}": _curve(r["curves"].mean(axis=0)) for c, r in runs.items()}


def amplitude(config: dict, seed: int) -> dict:
    levels = [float(x) for x in config["levels"]]
    runs = {f"x{a:g}": on_off(config, seed, amplitude=a) for a in levels}
    f, sd = _several(runs)
    lo, hi = f"x{min(levels):g}", f"x{max(levels):g}"
    # how much the amplitude moves over the run: the range of the trial mean, 1 s bins, after the first second
    spread = {c: float(np.ptp(r["amplitudes"].mean(axis=0)[1:])) for c, r in runs.items()}
    d = {"end_low_minus_high_hz": f[f"{lo}_end_hz"] - f[f"{hi}_end_hz"],
         "smallest_drop_hz": min(f[f"{c}_start_hz"] - f[f"{c}_end_hz"] for c in runs),
         "amplitude_range_low_over_high": spread[lo] / spread[hi]}
    return {"features": _table(f), "sd": _table(sd), "derived": _table(d)} | {
        f"amplitude_{c}": _curve(r["amplitudes"].mean(axis=0)) for c, r in runs.items()}


def bursts(config: dict, seed: int) -> dict:
    off, on, n = float(config["off_s"]), float(config["on_s"]), int(config["n_bursts"])
    end = off + on

    def one(s):
        win = [(off, end), *burst_windows(end + 1.0, n, 1.0, int(config["n_pulses"]), 130.0, 0.005)]
        r = record(_plant(config), ScheduledDBS(win, 130.0, 1.0, control_period_s=0.005), end + n + 1.0, s)
        _, f, p = windows_psd(_cut(r[ERNA], end - END_S, end))
        hz, am = [], []
        for a, _ in win[1:]:                      # the 100 ms from each burst's first pulse
            _, f, q = windows_psd(_cut(r[ERNA], a, a + 0.1))
            hz.append(float(peak(f, q[0], FIT_BAND)))
            am.append(float(_cut(r[AMPLITUDE], a, a + 0.1).mean()))
        return peak(f, p, FIT_BAND).mean(), _cut(r[AMPLITUDE], end - END_S, end).mean(), hz, am

    rows = _trials(config, seed, one)
    hz, am = np.mean([r[2] for r in rows], axis=0), np.mean([r[3] for r in rows], axis=0)
    f = {"cdbs_end_hz": np.mean([r[0] for r in rows]), "cdbs_end_amplitude": np.mean([r[1] for r in rows]),
         "last5_hz": hz[-5:].mean(), "last5_amplitude": am[-5:].mean(),
         "first5_hz": hz[:5].mean(), "first5_amplitude": am[:5].mean()}
    f |= {"rise_hz": f["last5_hz"] - f["cdbs_end_hz"], "rise_amplitude": f["last5_amplitude"] - f["first5_amplitude"]}
    return {"features": _table(f), "burst_frequency": _curve(hz), "burst_amplitude": _curve(am)}


def sessions(config: dict, seed: int) -> dict:
    windows = [tuple(map(float, w)) for w in config["windows_s"]]
    total = float(config["total_s"])
    noise_sd = 10 ** (-float(config["snr_db"]) / 20)     # awgn's default: the signal's power taken as 1

    def one(s):
        x = record(_plant(config), ScheduledDBS(windows, 130.0, 1.0, control_period_s=0.1), total, s, (ERNA,))[ERNA]
        x = x + noise_sd * np.random.default_rng([s, 7]).standard_normal(len(x))
        t, f, p = windows_psd(x, 1.0, 0.25)
        hz = peak(f, p, ANY)
        out = {}
        for i, (a, b) in enumerate(windows, 1):
            stop = windows[i][0] if i < len(windows) else total
            inside = (t >= a) & (t + 1 <= b)
            out[f"s{i}_first_hz"] = float(hz[inside][0])
            out[f"s{i}_end_hz"] = float(hz[inside & (t >= b - END_S)].mean())
            sel = (t >= b + 5) & (t + 1 <= stop)
            out[f"s{i}_off_hz"] = float(peak(f, p[sel].mean(axis=0), ANY))
            low = t[(t >= b) & (hz < 100.0)]
            out[f"s{i}_return_s"] = float(low[0] - b) if len(low) else total
        return out

    f = _mean(_trials(config, seed, one))
    k = [f"s{i}" for i in range(1, len(windows) + 1)]
    d = {"end_hz_low": min(f[f"{i}_end_hz"] for i in k), "end_hz_high": max(f[f"{i}_end_hz"] for i in k),
         "off_hz_low": min(f[f"{i}_off_hz"] for i in k), "off_hz_high": max(f[f"{i}_off_hz"] for i in k),
         "smallest_drop_hz": min(f[f"{i}_first_hz"] - f[f"{i}_end_hz"] for i in k),
         "slowest_return_s": max(f[f"{i}_return_s"] for i in k)}
    return {"features": _table(f), "derived": _table(d)}


def lowrate(config: dict, seed: int) -> dict:
    runs = {"3hz": on_off(config, seed, frequency_hz=3.0), "20hz": on_off(config, seed, frequency_hz=20.0),
            "20hz_full": on_off(config, seed, frequency_hz=20.0, depletion=False), "130hz": on_off(config, seed)}
    f, sd = _several(runs)
    d = {"end_130_minus_3_any_hz": f["130hz_end_any_hz"] - f["3hz_end_any_hz"],
         "full_amplitude_on_over_off": f["20hz_full_on_amplitude"] / f["20hz_full_off_amplitude"]}
    return {"features": _table(f), "sd": _table(sd), "derived": _table(d)}


FITTED_F = SETS["fitted"].f
VARIANTS = {
    "base": {},
    **{f"no_f{i}": {"overrides": {"f": tuple(0.0 if j == i else v for j, v in enumerate(FITTED_F))}} for i in range(5)},
    "sine": {"overrides": {"f": (0.0, 0.0, 1.0, 0.0, 0.0)}},      # amplitude 1 is ours
    "constant_prc": {"prc": "constant"},
    "low_omega": {"params": "low_omega"},
    "low_omega_rtp": {"params": "low_omega_rtp"},
}


def variants(config: dict, seed: int) -> dict:
    f, sd = _several({name: on_off(config, seed, **kw) for name, kw in VARIANTS.items()})
    keys = ("start_any_hz", "end_any_hz", "off_hz")
    change = {i: max(abs(f[f"no_f{i}_{k}"] - f[f"base_{k}"]) for k in keys) for i in range(5)}
    d = {"largest_change_without_f1_or_f2_hz": max(change[1], change[2]),
         "smallest_change_without_f0_f3_or_f4_hz": min(change[0], change[3], change[4]),
         "sine_on_minus_off_hz": abs(f["sine_end_any_hz"] - f["sine_off_hz"]),
         "low_omega_rtp_end_minus_base_hz": f["low_omega_rtp_end_any_hz"] - f["base_end_any_hz"]}
    return {"features": _table(f), "sd": _table(sd), "derived": _table(d)}


def slice_(config: dict, seed: int) -> dict:
    """Constant current into two oscillators. The constant also empties the pools as 130 Hz pulses would
    on average, which is our choice. Frequency: the mean phase advance per step (Eq. S.2)."""
    params = SETS["slice"].with_(**config.get("overrides", {}))
    off, on = round(float(config["off_s"]) * RATE_HZ), round(float(config["on_s"]) * RATE_HZ)
    drive = np.r_[np.zeros(off), np.full(on, SLICE_CONSTANT_FACTOR)]

    def one(s):
        row = {}
        for name, depletion in (("depleting", True), ("full", False)):
            net = Network(params, s, dt_s=float(config.get("dt_s", DT_S)), norm=config.get("norm", "mean"),
                          depletion=depletion)
            hz = net.run(drive)[:, RECORDED.index("phase_rate")]
            row |= {f"{name}_off_hz": hz[off // 2:off].mean(), f"{name}_onset_hz": hz[off:off + RATE_HZ].mean(),
                    f"{name}_end_hz": hz[-10 * RATE_HZ:].mean()}
        return row

    f = _mean(_trials(config, seed, one))
    return {"features": _table(f)}


def selfterm(config: dict, seed: int) -> dict:
    """The fit and slice measures for each reading in `norms`, on the same trial seeds. The end frequency
    is the mean peak above 5 Hz over the last 10 s, in 100 ms windows (half overlap) and in 1 s windows
    (25% overlap); §2.9 names both lengths."""
    off, on = float(config["off_s"]), float(config["on_s"])
    end, f, trials = off + on, {}, {}
    for norm in config["norms"]:
        def one(s):
            ctl = ScheduledDBS([(off, end)], 130.0, 1.0, control_period_s=0.1)
            r = record(_plant(config, norm=norm), ctl, end, s)
            last = _cut(r[ERNA], end - END_S, end)
            row = {"rest_hz": off_peak(_cut(r[ERNA], off / 2, off))}
            for name, width, overlap in (("100ms", 0.1, 0.5), ("1s", 1.0, 0.25)):
                _, freq, p = windows_psd(last, width, overlap)
                row[f"end_{name}_hz"] = float(peak(freq, p, ANY).mean())
            return row

        rows = _trials(config, seed, one)
        trials[f"rest_{norm}"] = _curve([r["rest_hz"] for r in rows])
        f |= {f"{norm}_{k}": v for k, v in _mean(rows).items()}
        f[f"{norm}_rest_median_hz"] = float(np.median([r["rest_hz"] for r in rows]))
        pair = slice_({**config, **config["slice"], "norm": norm}, seed)["features"]
        f |= {f"{norm}_slice_{k}": v for k, v in zip(pair["x"], pair["y"])}
    return {"features": _table(f), **trials}
