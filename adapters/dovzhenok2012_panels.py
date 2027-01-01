"""pawtrace panel entries for Dovzhenok & Rubchinsky 2012 (`fn(config, seed) -> series`).

dovzhenok2012-fig2   the three cells in the normal and parkinsonian states and after two lesions
dovzhenok2012-fig3   SNR1 against s1 at s2 = 1.1
dovzhenok2012-fig4   the four SNRs over s1 and s2
dovzhenok2012-fig5   SNR1 over s1 and the STN's AHP (A) or calcium (B) conductance, and without its T current
dovzhenok2012-fig6   SNR1 with slower (A) and faster (B) calcium in either cell
dovzhenok2012-fig7   SNR1 over the two delays
dovzhenok2012-fig8   SNR1 over s1 and s2 with the thalamocortical relay neuron, and that neuron on its own

Every run is 3 s discarded and 8.2 s analysed, as in the paper. A seed changes the starting state only. Where
we found no sweep range or step, the grid is ours (GRID below). "Tremor" means SNR1 of the STN
voltage of at least 3.7, the critical value the paper cites.

Config: `v_sf` (mV), `dt_ms`, `window_s` and `average` (plants/.../snr.py), `normal_g_sf` ("listed" = 0.25 from
the normal state's list; "modulated" = 0.5, what s1 = s2 = 1.5 gives) for Fig. 2A. Threads: SCRUFF_WIDTH.
"""
from __future__ import annotations

import os

import numpy as np

from plants.parkinsons.dovzhenok2012 import (
    NORMAL,
    PARKINSONIAN,
    Circuit,
    dopamine,
    random_start,
    relay_circuit,
    simulate_many,
    snr,
    spike_count,
    tremor_frequency,
    without_feedback,
    without_stn_output,
)
from plants.parkinsons.dovzhenok2012.snr import CRITICAL_SNR1

SKIP_MS, RUN_MS, SAMPLE_MS = 3000.0, 8200.0, 0.1  # Methods, Time-series Analysis; the sample period is ours

S = tuple(np.round(np.arange(1.0, 1.95, 0.1), 3))  # Fig. 4's printed range, 1 to 1.9; the step is ours
GRID = {
    "s1_line": tuple(np.round(np.arange(1.0, 2.01, 0.05), 3)),  # Fig. 3's printed range, 1 to 2
    "s": S,
    "conductance": tuple(np.round(np.arange(0.1, 1.01, 0.1), 3)),  # x the parkinsonian value; ours
    "eps_slow": tuple(np.round(np.arange(0.1, 1.01, 0.1), 3)),  # ours, around the printed 0.2
    "eps_fast": (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 14.0, 20.0),  # ours, around "an order of magnitude"
    "delay_ms": tuple(np.arange(0.0, 101.0, 5.0)),  # ours, around the printed 30 and 50 ms
}


def _measure(config: dict):
    def f(v: np.ndarray) -> dict:
        kw = {"window_s": float(config["window_s"]), "average": config["average"]}
        return {"snr": snr(v[:, 0], SAMPLE_MS, **kw), "snr_gpe": float(snr(v[:, 1], SAMPLE_MS, **kw)[0]),
                "freq": tremor_frequency(v[:, 0], SAMPLE_MS),
                "rate": [spike_count(v[:, i]) / (len(v) * SAMPLE_MS / 1000.0) for i in range(3)]}
    return f


def _run(circuits: list[Circuit], config: dict, seed: int, reduce) -> list:
    return simulate_many(circuits, [random_start(c, seed) for c in circuits], RUN_MS, skip_ms=SKIP_MS,
                         sample_ms=SAMPLE_MS, dt=float(config["dt_ms"]),
                         workers=int(os.environ.get("SCRUFF_WIDTH") or 1), reduce=reduce)


def _table(d: dict[str, float]) -> dict:
    return {"x": list(d), "y": [float(v) for v in d.values()], "kind": "table"}


def _curve(x, y) -> dict:
    return {"x": np.asarray(x, dtype=float).tolist(), "y": np.asarray(y, dtype=float).tolist(), "kind": "curve"}


def _grid(a, b, make, config, seed) -> tuple[np.ndarray, np.ndarray]:
    """(SNR1-4, frequency) with a along axis 0 and b along axis 1."""
    m = _run([make(x, y) for x in a for y in b], config, seed, _measure(config))
    shape = (len(a), len(b))
    return np.array([r["snr"] for r in m]).reshape(*shape, 4), np.array([r["freq"] for r in m]).reshape(shape)


def _maps(maps: dict) -> dict:
    """The full maps, flattened, for plotting: row = first axis."""
    out = {}
    for name, (a, b, z) in maps.items():
        out[f"map_{name}"] = _table({f"{x:g},{y:g}": z[i, j] for i, x in enumerate(a) for j, y in enumerate(b)})
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged."""
    _, inv, n = np.unique(np.ravel(x), return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2.0)[inv]


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    a, b = _rank(x), _rank(y)
    return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) and np.ptp(b) else float("nan")


def explained_by(z: np.ndarray, label: np.ndarray) -> float:
    """Share of z's variance between groups with the same label, corrected for the number of groups (adjusted
    R^2), so fewer, larger groups don't look worse."""
    z, label = np.ravel(z), np.ravel(label)
    groups = [z[label == u] for u in np.unique(label)]
    total, n, k = np.sum((z - z.mean()) ** 2), len(z), len(groups)
    if not total or n <= k:
        return float("nan")
    within = sum(np.sum((g - g.mean()) ** 2) for g in groups)
    return float(1.0 - (within / (n - k)) / (total / (n - 1)))


_KEYS = {"stage", "v_sf", "dt_ms", "window_s", "average", "normal_g_sf"}


def _circuit(strengths, config: dict, **kw) -> Circuit:
    if unknown := set(config) - _KEYS:
        raise ValueError(f"settings this version doesn't have: {sorted(unknown)}")
    return Circuit(strengths, V_SF=float(config["v_sf"]), **kw)


# ---------------------------------------------------------------- entries


def fig2(config: dict, seed: int) -> dict:
    g = {"listed": NORMAL, "modulated": dopamine(1.5, 1.5)}[config["normal_g_sf"]]
    pd = _circuit(PARKINSONIAN, config)
    cases = {"normal": _circuit(g, config), "pd": pd, "no_stn_output": without_stn_output(pd),
             "no_feedback": without_feedback(pd)}
    measure = _measure(config)
    runs = _run(list(cases.values()), config, seed, lambda v: (measure(v), v[:10_000:5].copy()))
    f, out = {}, {}
    for name, (m, v) in zip(cases, runs, strict=True):
        f |= {f"{name}_snr{i + 1}": m["snr"][i] for i in range(4)}
        f |= {f"{name}_gpe_snr1": m["snr_gpe"], f"{name}_freq": m["freq"]}
        f |= {f"{name}_{c}_rate": r for c, r in zip(("stn", "gpe", "fb"), m["rate"], strict=True)}
        out |= {f"{name}_{c}": _curve((np.arange(len(v)) * 5 + 1) * SAMPLE_MS, v[:, i])
                for i, c in enumerate(("stn", "gpe", "fb"))}
    return out | {"features": _table(f)}


def fig3(config: dict, seed: int) -> dict:
    s1 = GRID["s1_line"]
    z, _ = _grid(s1, (1.1,), lambda a, b: _circuit(dopamine(a, b), config), config, seed)
    y = z[:, 0, 0]
    half = len(y) // 2
    return {"snr1": _curve(s1, y),
            "features": _table({"first": y[0], "last": y[-1], "low_half": y[:half].mean(), "high_half": y[-half:].mean(),
                                "largest_drop": float(np.max(y[:-1] - y[1:])), "rises": int(np.sum(np.diff(y) > 0))})}


def fig4(config: dict, seed: int) -> dict:
    s = GRID["s"]
    z, freq = _grid(s, s, lambda a, b: _circuit(dopamine(a, b), config), config, seed)
    h = len(s) // 2
    f = {"corner_low": z[0, 0, 0], "corner_high": z[-1, -1, 0], "tremor_share": np.mean(z[:, :, 0] >= CRITICAL_SNR1)}
    for i in range(4):
        f[f"low_minus_high_snr{i + 1}"] = z[:h, :h, i].mean() - z[-h:, -h:, i].mean()
        if i:
            f[f"agree_snr{i + 1}"] = rank_correlation(z[:, :, 0], z[:, :, i])
    f["rises"] = int(np.sum(np.diff(z[:, :, 0], axis=0) > 0) + np.sum(np.diff(z[:, :, 0], axis=1) > 0))
    maps = {f"snr{i + 1}": (s, s, z[:, :, i]) for i in range(4)} | {"freq": (s, s, freq)}
    return _maps(maps) | {"features": _table(f)}


def fig5(config: dict, seed: int) -> dict:
    s, c = GRID["s"], GRID["conductance"]

    def ahp(a, x):
        k = _circuit(dopamine(a, 1.0), config)
        return k.with_strengths(g_AHP=x * PARKINSONIAN.g_AHP)

    def ca(a, x):
        k = _circuit(dopamine(a, 1.0), config)
        return k.with_stn(g_Ca=x * k.stn["g_Ca"])

    za, zc = _grid(s, c, ahp, config, seed)[0][:, :, 0], _grid(s, c, ca, config, seed)[0][:, :, 0]
    t = _run([_circuit(PARKINSONIAN, config).with_stn(g_T=0.0)], config, seed, _measure(config))[0]
    f = {"pd": za[0, -1], "no_t_current": t["snr"][0]}
    for name, z in (("ahp", za), ("ca", zc)):
        f |= {f"{name}_lowest": z[0, 0], f"{name}_trend": rank_correlation(np.array(c), z[0]),
              f"{name}_low_share": np.mean(z[:, 0] >= CRITICAL_SNR1)}
    return _maps({"ahp": (s, c, za), "ca": (s, c, zc)}) | {"features": _table(f)}


def fig6(config: dict, seed: int) -> dict:
    slow, fast = GRID["eps_slow"], GRID["eps_fast"]

    def make(es, eg):
        k = _circuit(PARKINSONIAN, config)
        return k.with_stn(eps=es * k.stn["eps"]).with_gpe(eps=eg * k.gpe["eps"])

    (zs, fs), (zf, ff) = (_grid(e, e, make, config, seed) for e in (slow, fast))
    zs, zf = zs[:, :, 0], zf[:, :, 0]
    eg, ef = np.array(slow), np.array(fast)
    held = (zs[:, eg > 0.35], zf[:, ef < 5.5])
    freqs = np.concatenate([fs[zs >= CRITICAL_SNR1], ff[zf >= CRITICAL_SNR1]])
    f = {"slow_held_share": np.mean(held[0] >= CRITICAL_SNR1), "slow_lost_share": np.mean(zs[:, eg < 0.15] >= CRITICAL_SNR1),
         "fast_held_share": np.mean(held[1] >= CRITICAL_SNR1), "fast_lost_share": np.mean(zf[:, ef > 13] >= CRITICAL_SNR1),
         # the middle 90%, so one odd cell of the map doesn't decide it
         "freq_spread": np.ptp(np.percentile(freqs, [5, 95])) if len(freqs) else float("nan"),
         "freq_median": np.median(freqs) if len(freqs) else float("nan")}
    maps = {"slow": (slow, slow, zs), "fast": (fast, fast, zf), "slow_freq": (slow, slow, fs), "fast_freq": (fast, fast, ff)}
    return _maps(maps) | {"features": _table(f)}


def fig7(config: dict, seed: int) -> dict:
    d = GRID["delay_ms"]
    z, _ = _grid(d, d, lambda ts, tg: _circuit(PARKINSONIAN, config, tau_s_ms=float(ts), tau_g_ms=float(tg)), config, seed)
    z = z[:, :, 0]
    ts, tg = np.meshgrid(d, d, indexing="ij")
    f = {"tremor_share": np.mean(z >= CRITICAL_SNR1), "by_difference": explained_by(z, tg - ts),
         "by_sum": explained_by(z, tg + ts)}
    return _maps({"snr1": (d, d, z)}) | {"features": _table(f)}


def fig8(config: dict, seed: int) -> dict:
    s = GRID["s"]
    z, freq = _grid(s, s, relay_circuit, config, seed)
    z = z[:, :, 0]
    alone = _run([relay_circuit(1.0, 1.0).with_strengths(g_SF=0.0)], config, seed, _measure(config))[0]
    h = len(s) // 2
    f = {"corner_low": z[0, 0], "s1_high": z[-1, 0], "low_minus_high_s1": z[:h].mean() - z[-h:].mean(),
         "relay_alone_hz": alone["rate"][2]}
    return _maps({"snr1": (s, s, z), "freq": (s, s, freq)}) | {"features": _table(f)}
