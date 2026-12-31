"""pawtrace panel entry for Tian et al. 2024: their PID (Eq. 10) on their printed response table.

Tests the controller on a table, not a brain model. Scores so far: controllers/essential_tremor/tian2024/README.md.
"""
from __future__ import annotations

from adapters.interface import SignalNeed
from adapters.pairing import Adapter
from controllers.essential_tremor.tian2024 import FrequencyPID
from plants.essential_tremor.tian2024_table import TablePlant

TARGETS = {"t1": 2.85e-4, "t2": 3.11e-4, "t3": 3.21e-4, "t4": 3.63e-4, "t5": 4.14e-4}  # mV^2, legend of Fig. 8B
KPS = {"kp1e2": 1e2, "kp1e3": 1e3, "kp1e4": 1e4, "kp5e4": 5e4, "kp1e5": 1e5}  # supplement Table 5
CASES = {**{k: (z, 1e3) for k, z in TARGETS.items()}, **{k: (TARGETS["t3"], kp) for k, kp in KPS.items()}}
MINUTES = (5, 10, 15, 20)
PERIOD_S = 20.0  # Eq. 10: 1/3 min


def pid_table(config: dict, seed: int) -> dict:
    """Frequency in force at 5, 10, 15 and 20 min, per printed row. The first frequency acts at time 0."""
    rows = []
    for name, (target, kp) in CASES.items():
        c = FrequencyPID(SignalNeed("emg_power", "mV^2"), target, kp=kp, ki=1e5, kd=5e3,  # section 3.6 and the supplement's note
                         u0=float(config["u0"]), u_min=10.0, u_max=200.0,  # the supplement's note
                         control_period_s=PERIOD_S, error_sum=config["error_sum"])
        trace = Adapter(c, TablePlant.tian2024(PERIOD_S)).run(20 * 60 + PERIOD_S, seed)
        rows += [(f"{name}_{m}min", trace.records[round(m * 60 / PERIOD_S)].stim.frequency_hz) for m in MINUTES]
    return {"features": {"x": [r[0] for r in rows], "y": [r[1] for r in rows], "kind": "table"}}
