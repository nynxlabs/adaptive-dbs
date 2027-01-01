"""Constants of Huang et al. (2026), Front Comput Neurosci 20:1950516, and its supplement.

Voltages in mV, times in ms, currents in uA/cm2, conductances in nS (Table 1). Cell constants sit in the
equations they belong to (`cells.py`, Supplementary Table S1).
"""
from __future__ import annotations

from dataclasses import dataclass

# Section 2.1.1 and Supplementary Fig. S3 caption. The cortex is two equal areas of 40 PY, 10 LTS and 10 cFS.
N_CELLS = {"PY": 80, "LTS": 20, "cFS": 20, "TC": 10, "RE": 10, "sFS": 10, "dMSN": 10, "iMSN": 10, "GPe": 10,
           "GPi": 10, "STN": 10}
CORTICAL_AREAS = 2

# Table S1: I_app ~ N(mean, variance 0.1). (healthy, PD); the cortical means don't change. The other cells get none.
I_APP_MEAN = {"PY": (1.8, 1.8), "LTS": (1.0, 1.0), "cFS": (0.55, 0.55), "GPe": (21.0, 8.0), "GPi": (22.0, 16.0),
              "STN": (33.0, 23.0)}
I_APP_VARIANCE = 0.1


@dataclass(frozen=True)
class Connection:
    """One entry of Table 1: inputs per receiving cell and the conductance in brackets."""

    inputs: int  # per cortical area where `areas` is 2
    g: float  # nS, except GPi to TC: a coefficient in the model's own units (Table 1 note)
    areas: int = 1


CONNECTIONS: dict[tuple[str, str], Connection] = {  # (sending, receiving), Table 1
    ("PY", "LTS"): Connection(40, 0.01),
    ("PY", "cFS"): Connection(40, 0.04),
    ("PY", "TC"): Connection(40, 0.0125, areas=2),
    ("PY", "RE"): Connection(40, 0.001, areas=2),
    ("PY", "sFS"): Connection(4, 0.399, areas=2),
    ("PY", "dMSN"): Connection(4, 0.08, areas=2),
    ("PY", "iMSN"): Connection(4, 0.08, areas=2),
    ("LTS", "PY"): Connection(10, 0.032),
    ("LTS", "LTS"): Connection(10, 0.015),
    ("cFS", "PY"): Connection(10, 0.032),
    ("cFS", "cFS"): Connection(10, 0.01),
    ("TC", "PY"): Connection(10, 0.01),
    ("TC", "LTS"): Connection(10, 0.01),
    ("TC", "cFS"): Connection(10, 0.04),
    ("TC", "RE"): Connection(10, 0.001),
    ("TC", "dMSN"): Connection(3, 0.056),
    ("TC", "iMSN"): Connection(3, 0.056),
    ("RE", "TC"): Connection(10, 0.003),
    ("RE", "RE"): Connection(9, 0.0067),
    ("sFS", "sFS"): Connection(2, 0.1),
    ("sFS", "dMSN"): Connection(3, 0.08),
    ("sFS", "iMSN"): Connection(3, 0.11),
    ("dMSN", "dMSN"): Connection(2, 0.02),
    ("dMSN", "iMSN"): Connection(2, 0.05),
    ("dMSN", "GPi"): Connection(3, 0.1),
    ("iMSN", "dMSN"): Connection(3, 0.03),
    ("iMSN", "iMSN"): Connection(2, 0.05),
    ("iMSN", "GPe"): Connection(4, 0.1),
    ("GPe", "GPe"): Connection(2, 0.5),
    ("GPe", "GPi"): Connection(2, 0.5),
    ("GPe", "STN"): Connection(2, 0.5),
    ("GPi", "TC"): Connection(1, 0.17),
    ("STN", "GPe"): Connection(2, 0.15),
    ("STN", "GPi"): Connection(2, 0.15),
    ("RET", "PY"): Connection(1, 0.01125),
    ("RET", "TC"): Connection(1, 1.5),
}

# Table 2, PD: fixed factors, and the ranges for cortical and thalamic input to the striatum
PD_FACTOR = {("PY", "sFS"): 0.7, ("sFS", "dMSN"): 0.8, ("sFS", "iMSN"): 0.8}
PD_RANGE = {"dMSN": (0.85, 0.95), "iMSN": (1.05, 1.15)}

# Section 2.3.1
DBS_HZ = 130.0
DBS_PHASE_MS = 0.06
DBS_UA_CM2 = 5000.0

# Section 2.3.2
SPIKE_MV = 0.0
BETA_HZ = (13.0, 30.0)
GAMMA_HZ = (30.0, 80.0)
NARROW_HZ = (38.0, 42.0)


def conductance(pre: str, post: str, *, pd: bool, striatal_input: float | None = None) -> float:
    """Table 1's conductance with Table 2's PD factor.

    In PD, input from PY and TC to the MSNs is scaled within a range (three severities). We haven't found which
    severity the PD runs use, so `striatal_input` has to be given for those connections.
    """
    g = CONNECTIONS[pre, post].g
    if not pd:
        return g
    if pre in ("PY", "TC") and post in PD_RANGE:
        low, high = PD_RANGE[post]
        if striatal_input is None:
            raise ValueError(f"{pre} to {post} in PD needs striatal_input, {low} to {high}")
        if not low <= striatal_input <= high:
            raise ValueError(f"striatal_input {striatal_input} is outside Table 2's {low} to {high}")
        return g * striatal_input
    return g * PD_FACTOR.get((pre, post), 1.0)
