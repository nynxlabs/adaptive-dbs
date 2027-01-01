"""Siddique et al. 2026's controller comparison (arXiv 2607.05453, §IV, Table IV): which copies run and
how they're scored. The plant side is extras/fleming2020/twin/studies/siddique2026.py.

Copies: DBS off, open loop at 2.5 mA, Fleming et al. 2020's on-off and dual-threshold controllers, and the
SiLIF-DBS controller under our default readings plus labelled variants with one change each. Every value is
the paper's or a choice of ours made before the runs; none is tuned to a result.

Scores per copy: power (Eq. 19) in uW of the 130 Hz, 60 us pulse train and as % of open loop; efficiency
(Eq. 20) computed two ways, on the beta that's left (`se_printed`) and on the beta removed
(`se_suppression`); mean beta ARV and the share of calls above the threshold.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from adapters.interface import SignalNeed
from adapters.scenarios.biswas2024 import ConstantAmplitude, suppression_efficiency
from controllers.parkinsons.baselines.threshold import DualThreshold
from controllers.parkinsons.siddique2026.silif import SilifController

PERIOD_S, DURATION_S = 0.02, 30.0
Z_E_KOHM, FREQ_HZ, PW_S, OPEN_LOOP_MA = 0.5, 130.0, 60e-6, 2.5
THRESHOLD_UV, LOWER_UV = 0.104, 0.05207
RAMP_MA_PER_S = 12.0        # Fleming 2020 Eq. (6): 3 mA in 250 ms
TO_UV = 1000.0              # the plant's beta ARV is in mV
BASELINES = ("off", "open_loop", "onoff", "dual")
SILIF: dict[str, dict[str, Any]] = {
    "silif": {},                                         # every default reading
    "silif_thr0304": {"threshold_uV": 0.0304},
    "silif_gated_ratio": {"input_map": "gated_ratio"},
    "silif_gated_constant": {"input_map": "gated_constant"},
    "silif_gain0.3": {"gain": 0.3},
    "silif_gain3": {"gain": 3.0},
    "silif_m7_rectified": {"m7_square": "rectified"},
    "silif_v150": {"v_rf": 0.27},                        # 150 Hz at I_base in our neuron
    "silif_v250": {"v_rf": 0.2356},                      # 250 Hz at I_base in our neuron
    "silif_causal": {"causal": True},                    # the amplitude one call late
}
LABELS = (*BASELINES, *SILIF)


def make_controller(label: str):
    if label in ("off", "open_loop"):
        return ConstantAmplitude(0.0 if label == "off" else OPEN_LOOP_MA, label=label, units="mV", to_uV=TO_UV)
    if label in ("onoff", "dual"):
        upper = THRESHOLD_UV / TO_UV
        return DualThreshold(SignalNeed("beta_arv", "mV", None), upper if label == "onoff" else LOWER_UV / TO_UV, upper,
                             mode="amplitude", amp_min=0.0, amp_max=3.0, ramp_up_per_s=RAMP_MA_PER_S,
                             ramp_down_per_s=RAMP_MA_PER_S, send_on=False, control_period_s=PERIOD_S)
    return SilifController(units="mV", to_uV=TO_UV, label=label, **SILIF[label])


def controller_state(c) -> dict:
    """What `act` changes, for a checkpoint."""
    if isinstance(c, SilifController):
        return c.state()
    return {"amp": c.amp, "on": c.on} if isinstance(c, DualThreshold) else {}


def set_controller_state(c, state: dict) -> None:
    if isinstance(c, SilifController):
        c.set_state(state)
    elif isinstance(c, DualThreshold):
        c.amp, c.on = float(state["amp"]), bool(state["on"])


def measures(amp: Mapping[str, np.ndarray], beta_mV: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Scores of one seed and arm; both maps hold every label's 20 ms series, `off` and `open_loop` included."""
    def power(a):
        return float(np.mean(np.asarray(a) ** 2)) * Z_E_KOHM * 1e3 * FREQ_HZ * PW_S
    p_open, out = power(amp["open_loop"]), {}
    for lab, a in amp.items():
        p, b = power(a), np.asarray(beta_mV[lab]) * TO_UV
        thr = SILIF.get(lab, {}).get("threshold_uV", THRESHOLD_UV)
        out[lab] = {"power_uW": p, "power_pct": 100.0 * p / p_open, "beta_mean_uV": float(b.mean()),
                    "beta_above_pct": 100.0 * float((b > thr).mean()),
                    "amp_min_mA": float(np.min(a)), "amp_max_mA": float(np.max(a)), "amp_mean_mA": float(np.mean(a)),
                    **{f"se_{num}": suppression_efficiency(b, np.asarray(beta_mV["off"]) * TO_UV, p, numerator=num)
                       if p > 0 else float("nan") for num in ("printed", "suppression")}}
    return out


def load(run_dir: str | Path) -> dict[tuple[str, int], dict[str, dict[str, float]]]:
    """{(arm, seed): measures} over the twin runner's chunks in run_dir."""
    amp: dict = {}
    beta: dict = {}
    for path in sorted(Path(run_dir).glob("seeds*/table.npz")):
        with np.load(path) as z:
            a, b = z["amp"], z["beta_end"]
            for i, key in enumerate(z["labels"]):
                lab, seed, arm = str(key).split("/")
                if lab in amp.setdefault((arm, int(seed)), {}):
                    raise ValueError(f"{key} is in two chunks")
                amp[arm, int(seed)][lab], beta.setdefault((arm, int(seed)), {})[lab] = a[i], b[i]
    return {k: measures(amp[k], beta[k]) for k in amp}


def panel(config: Mapping[str, Any], seed: int) -> dict:
    """pawtrace entry: one arm, one SiLIF reading (`silif`), from saved twin runs; missing runs give NaN."""
    got = load(config["run_dir"]).get((config["arm"], int(seed)), {})
    rows = {"silif": config["silif"], **{b: b for b in BASELINES}}
    names = [*BASELINES, "silif"]
    out = {k: {"kind": "table", "x": names, "y": [got.get(rows[r], {}).get(k, float("nan")) for r in names]}
           for k in ("power_pct", "se_printed", "se_suppression", "beta_mean_uV", "beta_above_pct", "amp_min_mA", "amp_max_mA")}
    out["runs"] = {"kind": "table", "x": names, "y": [float(rows[r] in got) for r in names]}
    return out


def neuron_panel(config: Mapping[str, Any], seed: int) -> dict:
    """pawtrace entry: the neuron alone, firing rate at I_base at each V_RF of the config."""
    from controllers.parkinsons.siddique2026.silif import TABLE_II, SilifNeuron
    rate = {v: SilifNeuron(v, m7_square=config["m7_square"]).firing_rate(TABLE_II.i_base) for v in config["v_rf"]}
    return {"rate_hz": {"kind": "table", "x": [f"{v:g}" for v in rate], "y": list(rate.values())}}
