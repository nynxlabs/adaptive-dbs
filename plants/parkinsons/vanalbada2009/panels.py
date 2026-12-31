"""Panel entries for the two van Albada & Robinson (2009) papers: ``fn(config, seed) -> series``.

Each returns a "features" table of named numbers. What a number is compared with comes in through the
config (``printed``), so nothing here says how the plant does. ``nu_scale`` (default 1) multiplies every
connection strength: wiring checks set it away from 1, so they exercise the code on another model.

Printed values are strings with two significant figures. ``rounds_to`` asks for the printed value after
rounding; ``units_off`` counts the distance in units of the printed second figure.
"""
from __future__ import annotations

import math
from decimal import Decimal

import numpy as np

from . import linear
from .fixed_point import fixed_point, loop_gains
from .model import BGTCS
from .params import IDX, Params
from .states import CYCLES, TABLE3, gpe_lesion

EIGHT = ("e", "d1", "d2", "p1", "p2", "z", "s", "r")   # Table 3's rows; "i" equals "e"


def units_off(value: float, printed: str) -> float:
    """|value - printed| in units of the printed number's second significant figure (0: of 0.1)."""
    d = Decimal(str(printed))
    exp = -1 if d == 0 else d.adjusted() - 1
    return float(abs(value - float(d)) / 10.0 ** exp)


def rounds_to(value: float, printed: str) -> bool:
    """Whether value, at two significant figures, is the printed number (0: within 0.05)."""
    want = float(printed)
    return abs(value) < 0.05 if want == 0 else float(f"{value:.2g}") == want


def _p(p: Params, config: dict) -> Params:
    k = float(config.get("nu_scale", 1.0))
    return p if k == 1.0 else p.with_changes(nu={a: k * v for a, v in p.nu.items()})


def _table(feats: dict[str, float]) -> dict:
    return {"features": {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}}


def _count_off(pairs, limit: float | None = None) -> int:
    """How many (value, printed) pairs differ after rounding, or by more than ``limit`` units if given.
    NaN counts as different."""
    return sum(not (rounds_to(v, s) if limit is None else units_off(v, s) <= limit + 1e-9) for v, s in pairs)


# ---------------------------------------------------------------- Paper I

def rates(config: dict, seed: int) -> dict:
    """Table 3's fixed-point rates, the number of fixed points, and rates against the drive."""
    out: dict[str, float] = {}
    for col, row in config["printed"].items():
        r = fixed_point(_p(TABLE3[col], config))
        out |= {f"{col}_{a}": r[a] for a in EIGHT}
        out[f"off_{col}"] = _count_off(zip((r[a] for a in EIGHT), row, strict=True))
    out["off_other"] = sum(out[f"off_{c}"] for c in config["printed"] if c not in ("a", "h"))
    p = _p(TABLE3["a"], config)
    out["n_fixed_points"] = len(fixed_point(p, which="all"))
    out["unstable_roots_low"] = linear.unstable_roots(p)
    by_drive = [fixed_point(p, phi_n=n) for n in config["phi_n"]]
    out["least_rise_with_drive"] = min(y[a] - x[a] for x, y in zip(by_drive, by_drive[1:]) for a in EIGHT)
    return _table(out)


# ---------------------------------------------------------------- Paper II, linear

def gains(config: dict, seed: int) -> dict:
    """§ 4.1's loop gains, and § 5.3's GPe lesion."""
    out: dict[str, float] = {}
    for name, col in (("healthy", "a"), ("full_pd", "h")):
        g = loop_gains(_p(TABLE3[col], config))
        out |= {f"{name}_{k}": v for k, v in g.items()}
        out[f"off_{name}"] = _count_off((g[k], s) for k, s in config["printed"][name].items())
    xi = float(config["lesion"])
    r0, r1 = (fixed_point(_p(gpe_lesion(x), config)) for x in (1.0, xi))
    g0, g1 = (loop_gains(_p(gpe_lesion(x), config)) for x in (1.0, xi))
    out["lesion_gee_plus_gei"] = g1["gee_plus_gei"]
    out |= {f"lesion_rate_change_{a}": r1[a] - r0[a] for a in EIGHT}
    out["lesion_largest_change_corticothalamic"] = max(r1[a] - r0[a] for a in ("e", "s", "r"))
    out["lesion_least_change_pallidal_stn"] = min(r1[a] - r0[a] for a in ("p1", "p2", "z"))
    loops = ("indirect", "hyperdirect", "stn_gpe")
    out |= {f"lesion_ratio_{k}": g1[k] / g0[k] for k in loops}
    out["lesion_largest_loop_ratio"] = max(abs(g1[k] / g0[k]) for k in loops)
    return _table(out)


def instabilities(config: dict, seed: int) -> dict:
    """Table 2: for each gain, the thresholds above and below the healthy value, and their frequencies.
    ``printed``: gain -> [upper, f, lower, f], null where the paper finds none. Instabilities found there
    are counted, apart from the gains in ``unbounded``, which are counted separately. ``known`` lists the gains
    whose answer we had before the run, also counted apart."""
    p, known, tol = _p(TABLE3["a"], config), set(config["known"]), float(config["max_units_off"])
    leave = tuple(map(tuple, config.get("leave_out", ())))   # loops to drop, see linear.det
    out: dict[str, float] = {}
    pairs: dict[str, list] = {k: [] for k in ("upper", "upper_f", "lower", "lower_f", "known")}
    absent = {False: 0, True: 0}
    for name, (up, up_f, low, low_f) in config["printed"].items():
        t = linear.thresholds(p, name, leave)
        for side, want, want_f in (("upper", up, up_f), ("lower", low, low_f)):
            v, f = t[side] or (math.nan, math.nan)
            out[f"{name}_{side}"], out[f"{name}_{side}_f"] = v, f
            if want is None:
                absent[name in config["unbounded"]] += t[side] is not None
            elif name in known:
                pairs["known"] += [(v, want), (f, want_f)]
            else:
                pairs[side].append((v, want))
                pairs[f"{side}_f"].append((f, want_f))
    for k, v in pairs.items():
        out[f"off_{k}"] = _count_off(v, tol)
        out[f"off_{k}_exact"] = _count_off(v)      # reported: how many don't round to the printed value
        out[f"n_{k}"] = len(v)
    out["absent_found"], out["absent_found_unbounded"] = absent[False], absent[True]
    return _table(out)


def _share(f: np.ndarray, S: np.ndarray, lo: float, hi: float, floor: float = 1.0, top: float = math.inf):
    """Power in lo <= f < hi over power in floor <= f < top, along the first axis (uniform f)."""
    band = lambda a, b: S[(f >= a) & (f < b)].sum(axis=0)
    return band(lo, hi) / band(floor, top)


def _total(config: dict) -> dict[str, float]:
    """What a share is a share of: ``total_hz`` = [lowest, highest) frequency; default 1 Hz and above."""
    lo, hi = config.get("total_hz", (1.0, math.inf))
    return {"floor": float(lo), "top": float(hi)}


def linear_spectra(config: dict, seed: int) -> dict:
    """§ 5.2: alpha roots, band shares of the linear cortical spectrum (percent), stability."""
    df = 0.01
    f = np.arange(0.5 * df, 500.0, df)
    leave = tuple(map(tuple, config.get("leave_out", ())))   # loops to drop, see linear.det
    out: dict[str, float] = {}
    total = {}
    for col in ("a", "b", "c", "d", "f", "h"):
        p = _p(TABLE3[col], config)
        S = np.abs(linear.response(p, f, leave)[:, IDX["e"]]) ** 2
        total[col] = S[f >= 1.0].sum()
        out[f"unstable_{col}"] = linear.unstable_roots(p, leave_out=leave)
        alpha = [r for r in linear.roots(p, leave) if 7.0 <= r.real < 12.0]
        out[f"alpha_hz_{col}"] = alpha[0].real if alpha else math.nan
        for band, (lo, hi) in {"theta": (3, 7), "alpha": (7, 12), "beta": (15, 25)}.items():
            out[f"{band}_{col}"] = 100 * _share(f, S, lo, hi, **_total(config))
            out[f"{band}_{col}_below_50hz"] = 100 * _share(f, S, lo, hi, top=50.0)   # reported
    out["unstable_total"] = sum(out[f"unstable_{c}"] for c in total)
    out |= {f"total_{c}": 100 * total[c] / total["a"] for c in total}
    return _table(out)


# ---------------------------------------------------------------- Paper II, simulated

def _phase_deg(x: np.ndarray, y: np.ndarray, f: float, dt: float) -> float:
    """Phase of x relative to y at f Hz, in (-180, 180]."""
    e = np.exp(-2j * np.pi * f * dt * np.arange(len(x))) * np.hanning(len(x))
    return float(np.degrees(np.angle(((x - x.mean()) @ e) * np.conj((y - y.mean()) @ e))))


def _peak_hz(x: np.ndarray, dt: float, lo: float, hi: float) -> float:
    """Frequency of the largest spectral peak in lo..hi Hz (Hann window, zero-padded fourfold)."""
    n = 4 * len(x)
    S = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n)) ** 2
    f = np.fft.rfftfreq(n, dt)
    k = np.nonzero((f >= lo) & (f <= hi))[0]
    j = k[np.argmax(S[k])]
    inside = 0 < j < len(S) - 1 and S[j] >= S[j - 1] and S[j] >= S[j + 1]
    return float(f[j]) if inside else math.nan


def limit_cycles(config: dict, seed: int) -> dict:
    """§ 5.1 / Fig. 8: gains, frequencies and phases of the four printed limit cycles, without noise.
    Each run starts at the low fixed point with the relay potential kicked by ``kick_mv``."""
    dt, out = float(config["dt"]), {}
    n_set, n = round(config["settle_s"] / dt), round(config["measure_s"] / dt)
    for case, base in CYCLES.items():
        p = _p(base, config)
        G = linear.gains(p) | loop_gains(p)
        G["ese"] = G["es"] * G["se"]
        out |= {f"{case}_{k}": G[k] for k in ("indirect", "hyperdirect", "ese")}
        out[f"off_gains_{case}"] = _count_off(((G[k], s) for k, s in config["printed"][case].items()),
                                              float(config["max_units_off"]))
        m = BGTCS(p, n=1, dt=dt, noise_sd=0.0)
        m.V[IDX["s"]] += float(config["kick_mv"])
        m.run(n_set, record=())
        x = {a: v[:, 0] for a, v in m.run(n, record=EIGHT, what="phi").items()}
        half = n // 2
        sd = [x["e"][:half].std(), x["e"][half:].std()]
        out[f"{case}_sd"], out[f"{case}_sd_ratio"] = sd[1], sd[1] / max(sd[0], 1e-300)
        alive = sd[1] > config["min_sd"] and out[f"{case}_sd_ratio"] > config["min_sd_ratio"]
        out[f"{case}_hz"] = f = _peak_hz(x["e"], dt, 1.0, 100.0) if alive else math.nan
        out[f"{case}_theta_hz"] = _peak_hz(x["e"], dt, 3.0, 7.0) if alive else math.nan
        others = {"stn": x["z"], "cortex": x["e"], "striatum": x["d1"] + x["d2"], "gpi": x["p1"]}
        for k, y in others.items():
            out[f"{case}_gpe_vs_{k}_deg"] = _phase_deg(x["p2"], y, f, dt) if alive else math.nan
    apart = lambda c, k: abs(out[f"{c}_gpe_vs_{k}_deg"])
    out["a_antiphase_miss_deg"] = float(np.max([180 - apart("a", k) for k in others]))
    out["b_inphase_miss_deg"] = float(np.max([apart("b", k) for k in others]))
    return _table(out)


def _epochs(x: np.ndarray, dt: float, epoch_s: float, window: str) -> tuple[np.ndarray, np.ndarray]:
    """Power spectrum averaged over successive epochs, each less its mean: f, S (f, lanes)."""
    n = round(epoch_s / dt)
    y = x[: len(x) // n * n].reshape(-1, n, x.shape[1])
    t = np.linspace(-1, 1, n)
    w = {"none": np.ones(n), "hann": np.hanning(n), "welch": 1 - t**2}[window]
    S = np.abs(np.fft.rfft((y - y.mean(axis=1, keepdims=True)) * w[None, :, None], axis=1)) ** 2
    return np.fft.rfftfreq(n, dt), S.mean(axis=0)


def _clear(d: np.ndarray, z: float) -> float:
    """Mean of paired differences over the half-width of its interval: at least 1 means clearly up."""
    se = d.std(ddof=1) / math.sqrt(len(d))
    return float(d.mean() / (z * se)) if se > 0 else math.nan


def noise_spectra(config: dict, seed: int) -> dict:
    """§ 5.2 / Fig. 11: band shares of the simulated firing rates under noise, in six states.

    Every lane is one repeat of the paper's protocol (``epochs`` successive epochs), and lane k gets the
    same noise in every state. Shares are percent of the power in ``total_hz``. ``fit_*`` is the
    distance of our mean from the printed value over ``z_value`` times the spread of single repeats plus
    half a unit of the last printed digit; the printed value is itself one repeat, so 1 is the limit.
    ``up_*`` and ``down_*`` are changes over the half-width of their interval (``z_direction``)."""
    dt, z = float(config["dt"]), float(config["z_direction"])
    n_set, n = round(config["settle_s"] / dt), round(config["epochs"] * config["epoch_s"] / dt)
    beta, theta, beta7, power, out = {}, {}, {}, {}, {}
    total = _total(config)
    for col in ("a", "b", "c", "d", "f", "h"):
        m = BGTCS(_p(TABLE3[col], config), n=int(config["lanes"]), dt=dt, noise_sd=float(config["noise_sd"]),
                  rng=np.random.default_rng(seed))
        m.run(n_set, record=())
        for a, x in m.run(n, record=EIGHT, what="phi").items():
            f, S = _epochs(x, dt, config["epoch_s"], "none")
            beta[col, a], theta[col, a] = 100 * _share(f, S, 15, 25, **total), 100 * _share(f, S, 3, 7, **total)
            beta7[col, a], power[col, a] = 100 * _share(f, S, 15, 25, floor=7.0), S[f >= 1.0].sum(axis=0)
            tapered = {w: 100 * _share(*_epochs(x, dt, config["epoch_s"], w), 15, 25, **total).mean()
                       for w in config.get("report_windows", ("hann",))}                 # reported
            out |= {f"beta_{col}_{a}": beta[col, a].mean(), f"beta_sd_{col}_{a}": beta[col, a].std(ddof=1),
                    f"theta_{col}_{a}": theta[col, a].mean(), f"beta7_{col}_{a}": beta7[col, a].mean(),
                    **{f"beta_{w}_{col}_{a}": v for w, v in tapered.items()},
                    f"sd_ratio_{col}_{a}": np.sqrt(power[col, a] / power["a", a]).mean()}
    for key, printed in config["printed"].items():             # e.g. beta_h_z, beta7_a_p2
        kind, col, a = key.split("_")
        v = {"beta": beta, "beta7": beta7}[kind][col, a]
        half = 0.5 * 10.0 ** Decimal(printed).as_tuple().exponent
        out[f"fit_{key}"] = abs(v.mean() - float(printed)) / (config["z_value"] * v.std(ddof=1) + half)
    up = lambda q, col, a, ref="a": _clear(q[col, a] - q[ref, a], z)
    out |= {f"up_beta_h_{a}": up(beta, "h", a) for a in EIGHT}
    out |= {f"down_beta_h_{a}": -out[f"up_beta_h_{a}"] for a in EIGHT}
    out["up_beta7_h_p2"] = up(beta7, "h", "p2")
    out["least_up_theta_h"] = min(up(theta, "h", a) for a in EIGHT)
    out["least_down_power_c"] = min(-up(power, "c", a) for a in ("e", "s", "r"))
    out["least_up_power_c"] = min(up(power, "c", a) for a in ("d2", "p1", "p2", "z"))
    out["least_up_beta_c"] = min(up(beta, "c", a) for a in ("e", "d1", "z"))
    out["least_down_power_b"] = min(-up(power, "b", a) for a in ("d1", "d2"))
    out["least_up_power_d"] = min(up(power, "d", a) for a in EIGHT)
    out["least_up_power_f_over_d"] = min(up(power, "f", a, "d") for a in EIGHT if a != "p2")
    return _table(out)


class _Pulsed(BGTCS):
    """The plant with a waveform (s^-1, one value per step) added to the cortical field phi_e."""
    wave: np.ndarray = np.zeros(1)

    def rates(self) -> np.ndarray:
        q = super().rates()
        q[self._ie] = q[self._ie] + (self.wave[self.t] if self.t < len(self.wave) else 0.0)
        return q


def _pulse(p: Params, config: dict, steps: int) -> np.ndarray:
    dt = float(config["dt"])
    x = np.where(np.arange(steps) < round(config["pulse_s"] / dt), float(config["pulse_rate"]), 0.0)
    if config["pulse_into"] == "phi_e":
        return x
    if config["pulse_into"] != "Q_e":
        raise ValueError(f"unknown pulse_into {config['pulse_into']!r}")
    t = (np.arange(steps) + 0.5) * dt                       # through the damped wave equation, which is linear
    k = p.gamma_e ** 2 * t * np.exp(-p.gamma_e * t) * dt
    size = 2 * steps
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(k, size), size)[:steps]


def early_response(x: np.ndarray, dt: float) -> dict[str, float]:
    """An excitation, inhibition, excitation sequence in x (change from rest; x[k] at (k + 1) dt), in ms:
    onset at 10% of the first peak, then the crossings of rest down and back up. NaN if absent."""
    out = dict.fromkeys(("onset_ms", "down_ms", "up_ms"), math.nan)
    small = 1e-6 * max(np.abs(x).max(), 1e-300)
    pos = np.nonzero(x > small)[0]
    if not len(pos):
        return out
    down = np.nonzero(x[pos[0]:] < -small)[0]
    end = pos[0] + down[0] if len(down) else len(x)
    peak = x[pos[0]:end].max()
    ms = lambda k: 1e3 * dt * (k + 1)
    out["onset_ms"] = ms(pos[0] + np.nonzero(x[pos[0]:end] >= 0.1 * peak)[0][0])
    if len(down):
        out["down_ms"] = ms(end)
        back = np.nonzero(x[end:] > small)[0]
        if len(back):
            out["up_ms"] = ms(end + back[0])
    return out


def transient(config: dict, seed: int) -> dict:
    """§ 4.2 / Fig. 6: answers to a square pulse at the cortex, healthy (a) and with the stronger
    indirect, weaker direct pathway (c). Peaks and troughs are taken in the first ``early_s``."""
    dt, out = float(config["dt"]), {}
    steps = round(config["early_s"] / dt)
    for col in ("a", "c"):
        p = _p(TABLE3[col], config)
        m = _Pulsed(p, n=1, dt=dt, noise_sd=0.0)
        m.wave = _pulse(p, config, steps + 1)
        for a, x in m.run(steps, record=("p1", "p2", "z"), what="phi").items():
            d = x[:, 0] - m.fixed_rates[a]
            out[f"{col}_{a}_peak"], out[f"{col}_{a}_trough"] = max(d.max(), 0.0), max(-d.min(), 0.0)
            if a == "p2":
                out |= {f"{col}_{k}": v for k, v in early_response(d, dt).items()}
    return _table(out)
