"""Numbers from a simulated trace: spikes, rate, pulse width, power, and the distance from the software model."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from controllers.parkinsons.siddique2026.silif import SilifNeuron

from .circuit import Setup, transient

MIN_SPIKES, LONG_S = 5, 5.0
RIPPLE_V = 0.01        # SOUT still moving by more than this after the last spike: not at rest


def crossings(t: np.ndarray, y: np.ndarray, level: float, rising: bool) -> np.ndarray:
    """Times where y passes `level`, by linear interpolation."""
    a, b = y[:-1], y[1:]
    i = np.flatnonzero((a < level) & (b >= level) if rising else (a >= level) & (b < level))
    return t[i] + (level - y[i]) / (y[i + 1] - y[i]) * (t[i + 1] - t[i])


def time_mean(t: np.ndarray, y: np.ndarray) -> float:
    return float(np.trapezoid(y, t) / (t[-1] - t[0]))


def spikes(tr: dict, s: Setup) -> tuple[np.ndarray, np.ndarray]:
    """(rise times, pulse widths) of SOUT at VDD/2; a pulse still high at the end has no width."""
    up = crossings(tr["time"], tr["v(sout)"], s.v_dd / 2, True)
    down = crossings(tr["time"], tr["v(sout)"], s.v_dd / 2, False)
    k = np.searchsorted(down, up)
    ok = k < len(down)
    return up, down[k[ok]] - up[ok]


def stopped(up: np.ndarray, t_end: float) -> bool:
    """It fired, then fell quiet: no spike in the second half of the run. Any rate would describe a burst that died out."""
    return bool(len(up) >= 3 and up[-1] < t_end / 2)


def measure(s: Setup) -> tuple[dict, dict]:
    """Simulate `s` (once more for 5 s if it spikes too rarely) and return (numbers, trace). Outcomes: 'steady' (regular, full
    swing: the only one with a rate), 'weak' (regular, short of full swing), 'uneven', 'ripple' (no spikes, still moving),
    'stopped' (fired, then at rest), 'silent' (under 3 spikes)."""
    tr = transient(s)
    up, width = spikes(tr, s)
    if len(up) < MIN_SPIKES and s.t_stop < LONG_S:
        s = replace(s, t_stop=LONG_S)
        tr = transient(s)
        up, width = spikes(tr, s)
    t = tr["time"]
    out = {"v_rf": s.v_rf, "i_syn_nA": s.i_syn * 1e9, "corner": s.corner, "temp_c": s.temp_c, "t_stop_s": s.t_stop,
           "n_spikes": int(len(up)), "outcome": "silent" if len(up) < 3 else "stopped" if stopped(up, t[-1]) else "uneven", "rate_hz": 0.0,
           "first_spikes_s": [float(x) for x in up[:3]], "last_spike_s": float(up[-1]) if len(up) else None,
           "first_pulse_us": float(width[0] * 1e6) if len(width) else None,
           "vrefn_max": float(tr["v(vrefn)"].max())}
    if out["outcome"] != "uneven":
        w = t > t[-1] / 2
        if np.ptp(tr["v(sout)"][t > 0.75 * t[-1]]) > RIPPLE_V:
            out["outcome"] = "ripple"
        out["end_drift_v"] = {k: float(np.ptp(tr[k][w])) for k in tr if k.startswith("v(")}
        out["end_state"] = {k: float(tr[k][-1]) for k in ("v(vmem)", "v(vcomp)", "v(n1)", "v(sout)", "v(vrefn)")}
    else:
        # judged on the second half, once the start has died away; with few spikes, on every interval but the first
        k = min(int(np.searchsorted(up, t[-1] / 2)), max(len(up) - 6, 1))
        isi = np.diff(up[k:])
        w = (t >= up[k]) & (t <= up[-1])
        out |= {"isi_spread": float(np.ptp(isi) / isi.mean()),
                "crossing_hz": float(1 / isi.mean()), "pulse_us": float(np.median(width[k:]) * 1e6),
                "vmem_peak": float(tr["v(vmem)"][w].max()), "vmem_min": float(tr["v(vmem)"][w].min()), "vrefn_peak": float(tr["v(vrefn)"][w].max()),
                "sout_max": float(tr["v(sout)"][w].max()), "sout_min": float(tr["v(sout)"][w].min())}
        if sensible(out, s):       # only steady, full-swing firing has a rate
            out |= {"outcome": "steady", "rate_hz": float(1 / isi.mean())}
        elif out["n_spikes"] >= MIN_SPIKES and out["isi_spread"] <= 0.01:
            out["outcome"] = "weak"      # regular, but SOUT doesn't swing 10-90 % of VDD: no rate, only crossing_hz
    tw = t[w]
    p = {"M3-M4 threshold stage": s.v_dd * time_mean(tw, tr["i(vm3)"][w]), "INV1": s.v_dd * time_mean(tw, tr["i(vm5)"][w]),
         "INV2 and M10": s.v_dd * time_mean(tw, tr["i(vm8)"][w]), "input current from VDD": s.v_dd * s.i_syn}
    out["power_nw"] = {k: v * 1e9 for k, v in p.items()} | {"total": sum(p.values()) * 1e9}
    out["supply_nw"] = -s.v_dd * time_mean(tw, tr["i(vdd)"][w]) * 1e9      # everything VDD delivers
    return out, tr


def sensible(m: dict, s: Setup) -> bool:
    """The plan's 'oscillates sensibly'."""
    return (m["outcome"] not in ("silent", "stopped") and m["n_spikes"] >= MIN_SPIKES and m["isi_spread"] <= 0.01
            and m["sout_max"] >= 0.9 * s.v_dd and m["sout_min"] <= 0.1 * s.v_dd)


def cycle(tr: dict, s: Setup) -> dict[str, np.ndarray]:
    """The last whole interval, spike to spike, with time from the first of the two spikes."""
    up, _ = spikes(tr, s)
    t = tr["time"]
    w = (t >= up[-2]) & (t <= up[-1])
    return {"t": t[w] - up[-2], **{k: tr[k][w] for k in tr if k.startswith("v(")}}


def model_cycle(s: Setup, n: int = 2000) -> dict[str, np.ndarray] | None:
    """The math model's interval at the same V_RF and current (Eq. 8-15, Table II), from a spike to the next."""
    neuron = SilifNeuron(s.v_rf)
    rate = neuron.firing_rate(s.i_syn)
    if rate == 0:
        return None
    steps = int(round(1 / rate / neuron.dt)) - 1      # stop one step short of the next spike
    neuron.v, neuron.phase = 0.0, 0
    k = np.unique(np.linspace(0, steps, n).astype(int))
    v, w = [neuron.v], [neuron.w]
    for m in np.diff(k):
        if neuron.advance(s.i_syn, int(m)):
            raise RuntimeError("the model spiked inside its own interval")
        v.append(neuron.v)
        w.append(neuron.w)
    return {"t": k * neuron.dt, "v(vmem)": np.array(v), "v(vrefn)": np.array(w), "rate_hz": rate}


def compare(tr: dict, s: Setup) -> dict:
    """RMS difference over the shorter of the two intervals, unstretched, as a share of the circuit's swing."""
    c, m = cycle(tr, s), model_cycle(s)
    if m is None:
        return {"model_rate_hz": 0.0, "nrms_vmem": float("nan"), "nrms_vrefn": float("nan")}
    t = np.linspace(0, min(c["t"][-1], m["t"][-1]), 5000)
    out = {"model_rate_hz": float(m["rate_hz"])}
    for name, key in (("vmem", "v(vmem)"), ("vrefn", "v(vrefn)")):
        a, b = np.interp(t, c["t"], c[key]), np.interp(t, m["t"], m[key])
        out[f"nrms_{name}"] = float(np.sqrt(np.mean((a - b) ** 2)) / np.ptp(c[key]))
    return out
