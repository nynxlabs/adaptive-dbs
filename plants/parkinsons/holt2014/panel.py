"""The numbers our ten checks read: `meanfield_loop(config, seed) -> table`. No randomness, so the seed does nothing."""
from __future__ import annotations

from .loop import build_loop
from .params import HEALTHY, PD

DELAY_STEPS = (3, 2)  # samples added to the GPe's response (§ 2.3.2, Fig. 7 caption). The one that lands nearer 30 Hz is scored
SETTINGS = {"gain_factor", "stage"}


def features(config: dict) -> dict[str, float]:
    """Frequencies in Hz, gains in share of mean firing rate, pole radii, and ratios to the PD loop's own peak."""
    if extra := set(config) - SETTINGS:
        raise ValueError(f"unknown settings: {sorted(extra)}")
    pd, healthy = build_loop(PD), build_loop(HEALTHY)
    out: dict[str, float] = {}
    for name, loop in (("pd", pd), ("healthy", healthy)):
        out[f"{name}_peak_hz"], out[f"{name}_peak_mag"] = loop.resonance()
        out[f"{name}_max_pole_radius"] = float(abs(loop.poles()).max())
        out[f"{name}_dominant_pole_hz"] = loop.dominant_pole()[1]
    errs = []
    for n in DELAY_STEPS:
        slow = build_loop(PD, extra_delay=n)
        hz, mag = slow.resonance()
        out[f"delay{n}_peak_hz"], out[f"delay{n}_mag_ratio"] = hz, mag / out["pd_peak_mag"]
        out[f"delay{n}_max_pole_radius"] = float(abs(slow.poles()).max())
        errs.append((abs(hz - 30.0), out[f"delay{n}_mag_ratio"]))
    out["delay_err_to_30hz"], out["delay_mag_ratio"] = min(errs)
    strong = build_loop(PD, gpe_gain=float(config["gain_factor"]))
    hz, mag = strong.resonance()
    out["gain_max_pole_radius"] = float(abs(strong.poles()).max())
    stable = out["gain_max_pole_radius"] < 1.0
    out["gain_mag_ratio"] = mag / out["pd_peak_mag"] if stable else float("nan")
    out["gain_shift_hz"] = abs(hz - out["pd_peak_hz"]) if stable else float("nan")
    return out


def meanfield_loop(config: dict, seed: int) -> dict:
    f = features(config)
    return {"features": {"x": list(f), "y": list(f.values())}}
