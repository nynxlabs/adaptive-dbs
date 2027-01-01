"""One comparison of the clinical adaptive-DBS rules on a plant that records an LFP and takes an
amplitude (written for the Fleming 2020 circuit): DBS off, open-loop DBS, Little et al.'s single
threshold and Bronte-Stewart et al.'s dual threshold. We ran a third rule in the same comparison. It
isn't published yet, so it isn't here.

**A port, not a replication:** the rules come from patient studies, so there's no clinical number to
match. The steps follow what the clinicians did, with the circuit as the patient:

1. `calibrate`: on calibration seeds, DBS off, at Vmin and at Vmax. Gives the beta peak and the dual
   threshold's two levels.
2. `ladder`, `refine` and `choose_threshold`: Little's threshold is the one that keeps stimulation on
   about half the time, found in closed loop: a fixed list of levels, then one finer pass.
3. `make_rules`: the controllers, frozen, for the test seeds, beside constant amplitudes.
4. `measures` per seed, `summarize` over seeds. The main one is `gain_over_constant`: a rule's
   suppression minus what a constant amplitude of the same power gives on the same seed.

Settings that are ours, not a paper's, are marked in `CLINICAL_DEFAULTS`.
`run_batch` steps many copies at once (the GPU twin), `run_on_plant` one `Plant`. licenses.yaml: `core`.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from adapters.beta_arv import peak_frequency
from adapters.beta_bursts import MAIN_PERCENTILE, RATE_HZ, common_threshold, dc_correct, find_bursts
from adapters.clinical_lfp import AmplitudeOnly, BetaStream, OnLfp
from adapters.interface import (
    ControllerNeeds,
    Observation,
    SignalNeed,
    SignalSpec,
    StimCommand,
    StimParam,
)
from adapters.pairing import Adapter
from controllers.parkinsons.brontestewart2020 import dual_threshold
from controllers.parkinsons.little2013 import ramped_threshold as single

CLINICAL_DEFAULTS: dict[str, Any] = {
    "fs": 2000.0, "control_period_s": 0.02, "lfp": "lfp", "lfp_units": "mV",
    "open_loop_mA": 2.5,      # Fleming 2020's open-loop amplitude; also Little's test amplitude
    "constants_mA": (1.1, 1.5, 2.0, 3.0),   # beside 0 and open loop: the curve every rule is held against
    "amp_min_mA": 1.1,        # Vmin, ours: where suppression starts in Fleming 2020, not a clinical benefit
    "amp_max_mA": 3.0,        # Vmax, ours: the circuit's upper bound
    "half_width_hz": 3.0,     # Little 2016, Tinkhauser 2017 Table 1: +-3 Hz in most subjects
    "filter_order": 2,        # ours
    "delay_s": 0.04,          # printed 30-40 ms; with a look every 20 ms, really 40-60 from the crossing
    "dual_smoothing_s": 0.4,  # ours: Little's window
    "calibration_settle_s": 2.0,   # ours: left out of the calibration and threshold-search runs
    "settle_s": 15.0,         # ours: left out of every scored run; the dual threshold's start needs it
    # reported beside the whole scored run: Fleming 2020's striatal input ends 22 s after the first call
    "windows_s": ((15.0, 22.0), (22.0, 45.0)),
    "burst_dc_window_s": 20.0,     # Tinkhauser's 20 s constant; reading it as a window is ours
    # thresholds to try, as multiples of the mean DBS-off beta amplitude (ours)
    "ladder": (0.3, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6),
    "refine_steps": 5,        # evenly spaced levels between the two ladder steps around 50%
    "impedance_kohm": 0.5, "frequency_hz": 130.0, "pulse_width_ms": 0.06,  # Fleming 2020; for power
}
MAIN_RULES = ("little", "dual")
RULES_RUN = 3      # main rules in the runs we report, the unpublished one included: intervals allow for all three
# little_printed: the printed average threshold; dual_high: started at Vmax
RULES = ("little", "little_printed", "dual", "dual_high")


def _cfg(config: Mapping[str, Any] | None) -> dict:
    unknown = set(config or {}) - set(CLINICAL_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    return {**CLINICAL_DEFAULTS, **(config or {})}


class Constant:
    """The same amplitude every period (0 = DBS off)."""

    def __init__(self, amplitude: float, control_period_s: float):
        self.amplitude = float(amplitude)
        self.needs = ControllerNeeds(signals=(), stim_params=frozenset({StimParam.AMPLITUDE}),
                                     stim_ranges={StimParam.AMPLITUDE: (self.amplitude,) * 2},
                                     control_period_s=control_period_s)

    def reset(self, seed: int) -> None:
        pass

    def act(self, observation: Observation) -> StimCommand:
        return StimCommand(amplitude=self.amplitude)


def constants(config: Mapping | None = None) -> dict[str, float]:
    """{label: mA} of the constant conditions, DBS off and open loop included, lowest first."""
    cfg = _cfg(config)
    amps = {"off": 0.0, "open_loop": cfg["open_loop_mA"], **{f"const_{a:g}": a for a in cfg["constants_mA"]}}
    return dict(sorted(amps.items(), key=lambda kv: kv[1]))


LABELS = (*constants(), *RULES)


class Replay:
    """A recorded amplitude trace played back whatever the beta does: one value per period, then the last one."""

    def __init__(self, amplitudes: Sequence[float], control_period_s: float):
        self.trace = np.asarray(amplitudes, dtype=float)
        if self.trace.ndim != 1 or not self.trace.size:
            raise ValueError("the trace must hold one amplitude per control period")
        limits = (float(self.trace.min()), float(self.trace.max()))
        self.needs = ControllerNeeds(signals=(), stim_params=frozenset({StimParam.AMPLITUDE}),
                                     stim_ranges={StimParam.AMPLITUDE: limits},
                                     control_period_s=control_period_s)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.k = 0

    def act(self, observation: Observation) -> StimCommand:
        a = float(self.trace[min(self.k, self.trace.size - 1)])
        self.k += 1
        return StimCommand(amplitude=a)


def next_seed(seeds: Sequence[int]) -> dict[int, int]:
    """{seed: the seed whose trace it gets}: the next one, and the first for the last. Every trace is used once,
    so a rule and its replays have the same power on average over the seeds."""
    s = sorted(seeds)
    if len(s) < 2:
        raise ValueError("a replay needs at least two seeds")
    return dict(zip(s, s[1:] + s[:1], strict=True))


# ---------------------------------------------------------------- readouts


def amplitude_stream(cfg: Mapping, centre_hz: float, window_s: float = single.SMOOTHING_S) -> BetaStream:
    return BetaStream(cfg["fs"], centre_hz, cfg["half_width_hz"], window_s=window_s, order=cfg["filter_order"])


# ---------------------------------------------------------------- calibration


def _after_onset(rec: Mapping, stream: BetaStream, cfg: Mapping, settle_s: float) -> np.ndarray:
    """The readout from `settle_s` after the first controller call, one value per LFP sample."""
    v = stream.series(np.concatenate([rec["pre_lfp"], rec["lfp"]]))
    return v[len(rec["pre_lfp"]) + int(round(settle_s * cfg["fs"])):]


def calibrate(off: Sequence[Mapping], at_min: Sequence[Mapping], at_max: Sequence[Mapping],
              config: Mapping | None = None) -> dict:
    """What the rules need, from runs at 0, Vmin and Vmax on the calibration seeds."""
    cfg = _cfg(config)
    settle = cfg["calibration_settle_s"]
    # one centre for all: the median over seeds of each DBS-off LFP's peak
    centre = float(np.median([peak_frequency(np.concatenate([r["pre_lfp"], r["lfp"]]), cfg["fs"]) for r in off]))

    def level(recs, window_s):
        return float(np.nanmean([np.nanmean(_after_onset(r, amplitude_stream(cfg, centre, window_s), cfg, settle))
                                 for r in recs]))

    w = cfg["dual_smoothing_s"]
    return {"centre_hz": centre, "beta_off": level(off, single.SMOOTHING_S),
            "beta_at_min": level(at_min, w), "beta_at_max": level(at_max, w)}


def little(cal: Mapping, threshold: float, config: Mapping | None = None):
    cfg = _cfg(config)
    need = SignalNeed("beta", cfg["lfp_units"])
    inner = single.RampedThreshold(need, threshold, amplitude=cfg["open_loop_mA"], ramp_s=single.RAMP_S,
                                   delay_s=cfg["delay_s"], control_period_s=cfg["control_period_s"])
    return _wrap(inner, amplitude_stream(cfg, cal["centre_hz"]), cfg)


def _wrap(inner, stream: BetaStream, cfg: Mapping):
    return OnLfp(AmplitudeOnly(inner), stream, SignalNeed(cfg["lfp"], cfg["lfp_units"]),
                 control_period_s=cfg["control_period_s"])


def ladder(cal: Mapping, multiples: Sequence[float], config: Mapping | None = None) -> dict[float, Any]:
    """{multiple of the DBS-off mean: Little's controller at that threshold}."""
    return {m: little(cal, m * cal["beta_off"], config) for m in multiples}


def refine(time_on: Mapping[float, Sequence[float]], config: Mapping | None = None) -> list[float]:
    """The finer pass: `refine_steps` levels between the closest step to 50% time on and the neighbour on
    the other side of 50%. Empty if no neighbour is on the other side."""
    n = _cfg(config)["refine_steps"]
    chosen = choose_threshold(time_on)
    mean, best = chosen["ladder"], chosen["multiple"]
    steps = sorted(mean)
    i = steps.index(best)
    side = mean[best] - single.TARGET_TIME_ON
    for j in (i - 1, i + 1):
        if 0 <= j < len(steps) and side * (mean[steps[j]] - single.TARGET_TIME_ON) < 0:
            lo, hi = sorted((best, steps[j]))
            return [round(float(m), 4) for m in np.linspace(lo, hi, n + 2)[1:-1]]
    return []


def choose_threshold(time_on: Mapping[float, Sequence[float]]) -> dict:
    """The ladder step whose mean time on is closest to 50% (ties: the higher threshold)."""
    mean = {m: float(np.mean(v)) for m, v in time_on.items()}
    best = min(mean, key=lambda m: (abs(mean[m] - single.TARGET_TIME_ON), -m))
    return {"multiple": best, "time_on": mean[best], "ladder": mean}


def make_rules(cal: Mapping, little_multiple: float, config: Mapping | None = None) -> dict[str, Any]:
    """Every condition of the comparison, by label (`LABELS`)."""
    cfg = _cfg(config)
    dt = cfg["control_period_s"]

    def dual(start):
        law = dual_threshold(SignalNeed("beta", cfg["lfp_units"]), beta_at_min=cal["beta_at_min"],
                             beta_at_max=cal["beta_at_max"], amp_min=cfg["amp_min_mA"],
                             amp_max=cfg["amp_max_mA"], amp_start=start, control_period_s=dt)
        return _wrap(law, amplitude_stream(cfg, cal["centre_hz"], cfg["dual_smoothing_s"]), cfg)

    return {**{lab: Constant(a, dt) for lab, a in constants(config).items()},
            "little": little(cal, little_multiple * cal["beta_off"], config),
            "little_printed": little(cal, single.THRESHOLD_OVER_MEAN * cal["beta_off"], config),
            "dual": dual(cfg["amp_min_mA"]), "dual_high": dual(cfg["amp_max_mA"])}


# ---------------------------------------------------------------- running


def run_batch(start: Callable[[], Mapping], step: Callable[[np.ndarray], Mapping], controllers: Sequence,
              duration_s: float, config: Mapping | None = None, *, state: Mapping | None = None,
              after: Callable[[int, Callable[[], dict]], None] | None = None) -> list[dict]:
    """Step B copies together. `start()` and `step(amplitudes)` return `lfp` (B, n), the samples since
    the last call, and `beta` (B,), the plant's own readout. One record per copy.

    To stop and go on later: `after(k, snapshot)` runs after every step k, and `snapshot()` gives this loop's
    whole state (picklable). Pass it back as `state`, with the plant put back to the same step, and the run goes
    on as if it had never stopped; `controllers` is then ignored for the saved ones."""
    cfg = _cfg(config)
    dt = cfg["control_period_s"]
    n = int(round(duration_s / dt))
    if abs(n * dt - duration_s) > 1e-9:
        raise ValueError("duration_s must be a whole number of control periods")
    spec = {cfg["lfp"]: SignalSpec(cfg["lfp"], cfg["lfp_units"], cfg["fs"])}
    if state is None:
        for c in controllers:
            c.reset(0)
        obs = start()
        pre = np.array(obs["lfp"], dtype=float)
        amps, betas, lfps = np.zeros((len(controllers), n)), np.zeros((len(controllers), n)), []
        now, first = np.zeros(len(controllers)), 0
    else:
        if state["amps"].shape != (len(controllers), n):
            raise ValueError("the saved state is of a run with other copies or another length")
        controllers, obs, pre, now = state["controllers"], state["obs"], state["pre"], state["now"].copy()
        amps, betas, lfps, first = state["amps"].copy(), state["betas"].copy(), [state["lfp"]], state["k"] + 1

    def snapshot() -> dict:
        return {"k": k, "controllers": controllers, "obs": {"lfp": np.asarray(obs["lfp"])}, "pre": pre, "now": now,
                "amps": amps, "betas": betas, "lfp": np.concatenate(lfps, axis=1)}

    for k in range(first, n):
        for i, c in enumerate(controllers):
            cmd = c.act(Observation((k - 1) * dt, k * dt, {cfg["lfp"]: np.asarray(obs["lfp"][i])}, spec))
            if cmd.amplitude is not None:
                now[i] = cmd.amplitude
        obs = step(now.copy())
        amps[:, k], betas[:, k] = now, obs["beta"]
        lfps.append(np.array(obs["lfp"], dtype=float))
        if after is not None:
            after(k, snapshot)
    lfp = np.concatenate(lfps, axis=1)
    return [{"pre_lfp": pre[i], "lfp": lfp[i], "beta_arv": betas[i], "amplitude": amps[i]}
            for i in range(len(controllers))]


def run_on_plant(controller, plant, duration_s: float, seed: int, *, beta: str = "beta_arv",
                 config: Mapping | None = None) -> dict:
    """The same record from one `Plant`, through the checking `Adapter`. A plant that returns no LFP at
    reset gives the readouts nothing to warm up on: the threshold rule stays off for its first 0.4 s."""
    cfg = _cfg(config)
    trace = Adapter(controller, plant).run(duration_s, seed)
    return {"pre_lfp": np.asarray(getattr(plant, "pre_dbs_lfp", np.zeros(0)), dtype=float),
            "lfp": trace.signal(cfg["lfp"]), "beta_arv": trace.signal(beta),
            "amplitude": np.array([r.stim.amplitude for r in trace.records])}


# ---------------------------------------------------------------- measures


def time_on(rec: Mapping, settle_s: float, config: Mapping | None = None) -> float:
    """Fraction of the run after `settle_s` with amplitude above zero, ramps included, as
    Little et al. 2013 count it."""
    cfg = _cfg(config)
    a = rec["amplitude"][int(round(settle_s / cfg["control_period_s"])):]
    return float(np.mean(a > 0))


def constant_at(amps: Sequence[float], suppression: Sequence[float], rms_mA: float, how: str) -> float:
    """Suppression (%) of a constant amplitude with the same power, i.e. at the rule's RMS amplitude, read
    from one seed's constant conditions: `how` = "pchip" (monotone cubic) or "linear"."""
    a, y = np.asarray(amps, dtype=float), np.asarray(suppression, dtype=float)
    if not a[0] <= rms_mA <= a[-1] + 1e-9:
        return math.nan
    if how == "linear":
        return float(np.interp(rms_mA, a, y))
    from scipy.interpolate import PchipInterpolator
    return float(PchipInterpolator(a, y)(min(rms_mA, a[-1])))


def _against_constants(recs: Mapping[str, Mapping], cfg: Mapping, start_s: float,
                       end_s: float | None) -> dict[str, dict]:
    """Beta, power and the gain over a constant of the same power, from `start_s` to `end_s` of the runs."""
    dt = cfg["control_period_s"]
    cut = slice(int(round(start_s / dt)), None if end_s is None else int(round(end_s / dt)))
    # kOhm mA^2 = 1e3 uW, times the pulse duty cycle
    to_uW = 1e3 * cfg["impedance_kohm"] * cfg["frequency_hz"] * cfg["pulse_width_ms"] * 1e-3
    beta = {lab: float(np.mean(r["beta_arv"][cut])) for lab, r in recs.items()}
    square = {lab: float(np.mean(r["amplitude"][cut] ** 2)) for lab, r in recs.items()}
    supp = {lab: 100.0 * (1.0 - b / beta["off"]) for lab, b in beta.items()}
    const = constants(cfg)
    curve = (list(const.values()), [supp[c] for c in const])
    return {lab: {
        "beta_mean": beta[lab], "suppression_pct": supp[lab], "amplitude_rms": math.sqrt(square[lab]),
        **{k: supp[lab] - constant_at(*curve, math.sqrt(square[lab]), how)
           for k, how in (("gain_over_constant", "pchip"), ("gain_over_constant_linear", "linear"))},
        "power_uW": to_uW * square[lab], "power_pct": 100.0 * square[lab] / square["open_loop"]} for lab in recs}


def measures(recs: Mapping[str, Mapping], centre_hz: float, config: Mapping | None = None) -> dict[str, dict]:
    """Every measure for one seed's runs, {label: {...}}; `recs` must hold every constant condition.
    Those against the constants come again for each of `windows_s` the run covers: `<measure>@<from>-<to>s`."""
    cfg = _cfg(config)
    k0 = int(round(cfg["settle_s"] / cfg["control_period_s"]))
    every = int(round(cfg["fs"] / RATE_HZ))
    # Tinkhauser et al. 2017: remove the slow baseline, then threshold. The baseline is taken over the
    # whole stimulated stretch (from calibration_settle_s on) and the scored window cut out after
    early = cfg["calibration_settle_s"]
    skip = int(round((cfg["settle_s"] - early) * RATE_HZ))
    env = {lab: dc_correct(_after_onset(r, amplitude_stream(cfg, centre_hz), cfg, early)[::every],
                           RATE_HZ, cfg["burst_dc_window_s"])[skip:] for lab, r in recs.items()}
    whole = _against_constants(recs, cfg, cfg["settle_s"], None)
    length_s = len(recs["off"]["amplitude"]) * cfg["control_period_s"]
    parts = {f"{a:g}-{b:g}s": _against_constants(recs, cfg, a, b)
             for a, b in cfg["windows_s"] if b <= length_s + 1e-9}
    out = {}
    for lab, r in recs.items():
        a = r["amplitude"][k0:]
        # Tinkhauser et al. 2017: one threshold for no stimulation, conventional DBS and the rule
        thr = common_threshold([env[c] for c in dict.fromkeys(("off", "open_loop", lab))], MAIN_PERCENTILE)
        b, b0 = find_bursts(env[lab], RATE_HZ, thr), find_bursts(env["off"], RATE_HZ, thr)
        out[lab] = {
            **whole[lab], **{f"{k}@{w}": v for w, part in parts.items() for k, v in part[lab].items()},
            "time_on": time_on(r, cfg["settle_s"], config), "amplitude_mean": float(a.mean()),
            "amplitude_travel_per_s": float(np.abs(np.diff(a)).mean() / cfg["control_period_s"]),
            "burst_rate_per_s": b.rate_per_s, "burst_mean_s": b.mean_duration_s,
            "burst_rate_off_per_s": b0.rate_per_s, "burst_mean_off_s": b0.mean_duration_s}
    return out


def _ci(x: np.ndarray, level: float = 0.95) -> dict:
    from scipy.stats import t
    x = x[np.isfinite(x)]
    n = len(x)
    m, sd = (float(x.mean()), float(x.std(ddof=1))) if n > 1 else (float(x.mean()) if n else math.nan, math.nan)
    h = float(t.ppf((1 + level) / 2, n - 1)) * sd / math.sqrt(n) if n > 1 else math.nan
    return {"n": n, "mean": m, "sd": sd, f"ci{100 * level:.3g}": [m - h, m + h]}


COMPARED = ("suppression_pct", "power_pct", "gain_over_constant")


def summarize(per_seed: Sequence[Mapping[str, Mapping[str, float]]]) -> dict:
    """Mean, SD and 95% t interval over seeds of every measure (`gain_over_constant` is already a paired
    difference), and of the paired differences between the main rules, open loop and the two dual starts."""
    labels = list(per_seed[0])
    col = {(lab, k): np.array([s[lab][k] for s in per_seed], dtype=float)
           for lab in labels for k in per_seed[0][lab]}
    pairs = [(a, b) for i, a in enumerate(MAIN_RULES) for b in MAIN_RULES[:i]]
    pairs += [(a, "open_loop") for a in MAIN_RULES] + [("dual_high", "dual")]
    return {"measures": {lab: {k: _ci(col[lab, k]) for k in per_seed[0][lab]} for lab in labels},
            "paired": {k: {f"{a} - {b}": _ci(col[a, k] - col[b, k]) for a, b in pairs} for k in COMPARED}}
