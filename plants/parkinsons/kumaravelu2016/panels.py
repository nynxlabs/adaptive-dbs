"""Panel contracts for pawtrace: fn(config, seed) -> {series_name: series}.

Each contract runs the paper's protocol with n_seeds networks side by side (seed streams
derived from ``seed``) and returns the means the gates check. Panel YAMLs:
papers/kumaravelu2016/panels/*.yaml.

config keys (all optional):
  plant         dict passed to build() on top of the panel's own keys (e.g. a candidate flag)
  duration_ms   analysed time per network (sim.duration_rates: 10 s)
  transient_ms  skipped at the start (gap.transient)
  n_seeds       networks per condition (sim.duration_rates: 10)
  freqs_hz      DBS frequencies for fig11e
  ctx_hz        cortical pulses during the rate/spectrum runs (0 = off; 1 = the §3 protocol,
                candidate reading cand.fig6_ctx_protocol of out.firing_rate_protocol)

Results are cached under runs/k16_cache/ keyed by the config, the seed and a hash of the
plant's source files, so the Fig. 6 and Fig. 8 panels share one simulation.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import band_power, population_spectrum
from .run import simulate

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "runs" / "k16_cache"
SOURCES = ("params.py", "cortex.py", "striatum.py", "stn.py", "pallidum.py", "thalamus.py",
           "synapses.py", "network.py", "dbs.py", "run.py", "analysis.py", "fast.py", "jaxnet.py")
POPS = ("str", "stn", "gpe", "gpi")
LABELS = {"str": "Str", "stn": "STN", "gpe": "GPe", "gpi": "GPi"}
DEFAULT_FREQS = [0.0, 10.0, 20.0, 35.0, 50.0, 80.0, 100.0, 130.0, 155.0, 180.0]


def _source_hash() -> str:
    h = hashlib.sha256()
    for name in SOURCES:
        p = HERE / name
        if p.exists():
            h.update(name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


def _cached(kind: str, key: dict, fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    blob = json.dumps({"kind": kind, "key": key, "src": _source_hash()}, sort_keys=True, default=float)
    path = CACHE / f"{kind}_{hashlib.sha256(blob.encode()).hexdigest()[:20]}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = fn()
    path.write_bytes(pickle.dumps(out))
    return out


def _opts(config: dict) -> dict:
    return {
        "plant": dict(config.get("plant") or {}),
        "duration_ms": float(config.get("duration_ms", 10000.0)),
        "transient_ms": float(config.get("transient_ms", 500.0)),
        "n_seeds": int(config.get("n_seeds", 10)),
        "ctx_hz": float(config.get("ctx_hz", 0.0)),
    }


def _state_run(state: str, o: dict, seed: int) -> dict:
    """Rates and spike spectra of one state, n_seeds networks (cached)."""
    def go():
        stim = {"ctx": {"freq_hz": o["ctx_hz"]}} if o["ctx_hz"] > 0 else None
        res = simulate({**o["plant"], "state": state, "n_networks": o["n_seeds"]}, seed,
                       o["duration_ms"], stim, transient_ms=o["transient_ms"])
        n = o["n_seeds"]
        r = res["rates"]
        rates = {"str": float(np.concatenate([r["dstr"], r["idstr"]], axis=1).mean()),  # gap.str_rate_pooling
                 **{p: float(r[p].mean()) for p in ("stn", "gpe", "gpi", "th", "rs")}}
        spectra = {}
        for p in ("stn", "gpe", "gpi"):
            f, s = population_spectrum(res["spikes"][p], n, res["t0_ms"], res["t1_ms"])
            spectra[p] = s.mean(axis=0)
        return {"rates": rates, "freqs": f, "spectra": spectra}
    return _cached("state", {"state": state, **o, "seed": seed}, go)


def fig6_rates(config: dict, seed: int) -> dict[str, Any]:
    """Fig. 6: mean firing rate per population, healthy and PD (bars Str, STN, GPe, GPi)."""
    o = _opts(config)
    out = {}
    for state in ("healthy", "pd"):
        r = _state_run(state, o, seed)["rates"]
        out[f"rate_{state}"] = {"x": [LABELS[p] for p in POPS], "y": [r[p] for p in POPS], "kind": "bars"}
    return out


def fig8_spectra(config: dict, seed: int) -> dict[str, Any]:
    """Fig. 8A-C: STN, GPe, GPi spike spectra (per-neuron multitaper, averaged), healthy and PD,
    plus the rates of the same runs (for the active-STN preconditions)."""
    o = _opts(config)
    out = {}
    for state in ("healthy", "pd"):
        run = _state_run(state, o, seed)
        out[f"rate_{state}"] = {"x": [LABELS[p] for p in POPS], "y": [run["rates"][p] for p in POPS], "kind": "bars"}
        f = run["freqs"]
        m = (f >= 1.0) & (f <= 50.0)
        for p in ("stn", "gpe", "gpi"):
            out[f"{p}_{state}"] = {"x": f[m].tolist(), "y": run["spectra"][p][m].tolist()}
    return out


def fig11e_dbs(config: dict, seed: int) -> dict[str, Any]:
    """Fig. 11E: PD GPi 7-35 Hz power during STN DBS, % of the same networks without DBS."""
    o = _opts(config)
    freqs = [float(x) for x in config.get("freqs_hz", DEFAULT_FREQS)]
    if 0.0 not in freqs:
        freqs = [0.0] + freqs

    def go():
        n, k = o["n_seeds"], len(freqs)
        # one batch: network (i, j) = seed stream j at frequency i. Seed streams repeat per
        # frequency so every frequency is normalised by the same networks without DBS.
        res = simulate({**o["plant"], "state": "pd", "n_networks": n * k, "seed_streams": n}, seed,
                       o["duration_ms"], {"dbs": {"freq_hz": np.repeat(freqs, n)}},
                       transient_ms=o["transient_ms"])
        f, s = population_spectrum(res["spikes"]["gpi"], n * k, res["t0_ms"], res["t1_ms"])
        power = band_power(f, s).reshape(k, n)  # out.band_power
        return power
    power = _cached("dbs", {**o, "freqs": freqs, "seed": seed}, go)
    base = power[freqs.index(0.0)]
    pct = 100.0 * (power / np.where(base > 0, base, np.nan)).mean(axis=1)
    return {"gpi_power_pct": {"x": freqs, "y": pct.tolist()}}
