"""pawtrace entry for panel siddique2026/silif-circuit: the V_RF curve at one current, and one operating point in full."""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from .circuit import Setup
from .measure import compare, measure

WORKERS = 4


def panel(config: Mapping[str, Any], seed: int) -> dict:
    """`seed` is unused: the simulation has no randomness."""
    base = Setup(corner=config["corner"], temp_c=config["temp_c"], i_syn=config["i_syn_nA"] * 1e-9)
    grid = list(config["v_rf_grid"])
    point, _ = measure(replace(base, v_rf=config["v_rf"]))
    if point["outcome"] != "steady":
        # the plan's stop rule: no grid, so nothing to score
        raise RuntimeError(f"not scored: at {config['v_rf']} V the circuit is '{point['outcome']}', so the plan stops here")
    setups = [replace(base, v_rf=v) for v in dict.fromkeys([*grid, config["v_rf"]])]

    def one(s: Setup):
        m, tr = measure(s)
        # traces are large: keep only the operating point's comparison
        return m, compare(tr, s) if s.v_rf == config["v_rf"] and m["rate_hz"] > 0 else None

    with ThreadPoolExecutor(WORKERS) as pool:
        done = dict(zip([s.v_rf for s in setups], pool.map(one, setups)))
    m, c = done[config["v_rf"]]
    rates = [done[v][0]["rate_hz"] for v in grid]
    firing = [r for r in rates if r > 0]
    nan = float("nan")
    c = c or {"model_rate_hz": nan, "nrms_vmem": nan, "nrms_vrefn": nan}
    scalars = {
        "slowest firing rate on the grid (Hz)": min(firing, default=nan),
        "fastest firing rate on the grid (Hz)": max(firing, default=nan),
        "SOUT pulse width (us)": m.get("pulse_us", nan),
        "math model rate (Hz)": c["model_rate_hz"],
        "VMEM RMS difference / circuit swing": c["nrms_vmem"],
        "VREFN RMS difference / circuit swing": c["nrms_vrefn"],
        "VMEM peak (V)": m.get("vmem_peak", nan),
        "VREFN peak (V)": m.get("vrefn_peak", nan),
    }
    return {"rate_hz": {"kind": "curve", "x": grid, "y": rates},
            "scalars": {"kind": "table", "x": list(scalars), "y": list(scalars.values())},
            "power_nw": {"kind": "table", "x": list(m["power_nw"]), "y": list(m["power_nw"].values())}}
