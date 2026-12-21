"""Compare the plant with the paper's validation numbers (Fig. 6, Fig. 8, Fig. 11E).

    timeout 3600 uv run python -m plants.parkinsons.kumaravelu2016.validate --out runs/k16_validate.json

Parts (each writes its results into the JSON as it finishes):
  rates      healthy vs PD, n seeds side by side: rates (claim.rate_*), spectra peaks (claim.peak_*)
  rates_ctx  the same with 1 Hz cortical pulses on (ctxstim.pulse), the validation protocol of §3
  dbs        PD with STN DBS at several frequencies: GPi 7-35 Hz power, % of the 0 Hz run (Fig. 11E)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .analysis import band_power, population_spectrum
from .run import simulate

POPS = ("dstr", "idstr", "stn", "gpe", "gpi", "th", "rs", "fsi")


def _summary(res, n):
    rates = {p: {"mean": float(res["rates"][p].mean()),
                 "se": float(res["rates"][p].mean(axis=1).std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0}
             for p in POPS}
    rates["str"] = {"mean": float((res["rates"]["dstr"].mean() + res["rates"]["idstr"].mean()) / 2)}
    spectra = {}
    for p in ("stn", "gpe", "gpi"):
        f, s = population_spectrum(res["spikes"][p], n, res["t0_ms"], res["t1_ms"])
        m = (f >= 5) & (f <= 40)
        mean_s = s.mean(axis=0)
        spectra[p] = {"peak_hz_5_40": float(f[m][np.argmax(mean_s[m])]),
                      "power_7_35": float(band_power(f, mean_s)),
                      "alpha_7_12": float(band_power(f, mean_s, 7, 12)), "beta_13_30": float(band_power(f, mean_s, 13, 30))}
    return {"rates": rates, "spectra": spectra}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="rates,rates_ctx,dbs")
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--duration-ms", type=float, default=5000.0)
    ap.add_argument("--freqs", default="0,10,20,45,80,130,180")
    ap.add_argument("--seed", type=int, default=2016)
    args = ap.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {"args": vars(args)}
    n = args.n_seeds

    def save():
        out_path.write_text(json.dumps(result, indent=1))

    for part in args.parts.split(","):
        t = time.time()
        if part in ("rates", "rates_ctx"):
            stim = {"ctx": {"freq_hz": 1.0}} if part == "rates_ctx" else None
            result[part] = {}
            for state in ("healthy", "pd"):
                res = simulate({"state": state, "n_networks": n}, args.seed, args.duration_ms, stim)
                result[part][state] = _summary(res, n)
                print(part, state, {p: round(v["mean"], 1) for p, v in result[part][state]["rates"].items()}, flush=True)
        elif part == "dbs":
            freqs = [float(x) for x in args.freqs.split(",")]
            res = simulate({"state": "pd", "n_networks": len(freqs)}, args.seed, args.duration_ms,
                           {"dbs": {"freq_hz": np.array(freqs)}})
            f, s = population_spectrum(res["spikes"]["gpi"], len(freqs), res["t0_ms"], res["t1_ms"])
            power = band_power(f, s)
            base = power[freqs.index(0.0)] if 0.0 in freqs else np.nan
            result["dbs"] = {"freqs_hz": freqs, "gpi_power_7_35": power.tolist(),
                             "gpi_power_pct_of_pd": (100 * power / base).tolist(),
                             "stn_rate": res["rates"]["stn"].mean(axis=1).tolist(),
                             "gpe_rate": res["rates"]["gpe"].mean(axis=1).tolist(),
                             "gpi_rate": res["rates"]["gpi"].mean(axis=1).tolist()}
            print("dbs", dict(zip(freqs, np.round(100 * power / base, 1))), flush=True)
        result.setdefault("runtime_s", {})[part] = round(time.time() - t, 1)
        save()


if __name__ == "__main__":
    main()
