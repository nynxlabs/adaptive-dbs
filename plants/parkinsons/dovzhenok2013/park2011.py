"""Twelve parameter values from Park, Worth & Rubchinsky 2011 (Phys. Rev. E 83:042901). **Not a complete set.**

Dovzhenok et al. 2013 take their cell and synapse parameters from that paper. Its note [11] gives the twelve values
it changed, and names two earlier papers for the rest: Best et al. 2007 for the neurons and Terman et al. 2002 for
the synapses. This version uses neither. `network_params` stops with `IncompleteParameters` and names
what's missing; nothing is filled in.

Facts only, from the author manuscript on PubMed Central (PMC3100589), written in our own words.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from .params import CellParams, Fn, NetworkParams, SynapseParams

STATED = "stated for the same model"
INFERRED = "our reading"  # which of our parameters the value belongs to is our choice
SOURCE = "Park et al. 2011, note [11]"


@dataclass(frozen=True)
class Printed:
    """One value. `unit` is empty where we didn't find one."""

    value: float
    unit: str
    label: str
    reading: str = ""


PRINTED: dict[str, dict[str, Printed]] = {
    "stn": {
        "g_Na": Printed(50.0, "nS/um^2", STATED),
        "g_K": Printed(40.0, "nS/um^2", STATED),
        "I_app": Printed(10.0, "pA/um^2", STATED),
    },
    "gpe": {
        "eps": Printed(0.0055, "", STATED),
        "k_Ca": Printed(3.0, "", INFERRED, "taken as the calcium removal, k_Ca"),
    },
    "gpe_to_stn": {
        "beta": Printed(0.14, "", INFERRED, "taken as the closing rate of the synapse a GPe cell drives"),
    },
    "stn_to_gpe": {
        "g": Printed(0.4, "", STATED),
    },
}

# The other five of the twelve, each for one slow gate. Not used yet: we haven't settled where they go in the gate equation.
PHI: dict[str, dict[str, float]] = {"stn": {"n": 5.0, "h": 5.0, "r": 2.0}, "gpe": {"n": 0.3, "h": 0.1}}

# Set by Dovzhenok et al. 2013 themselves (Fig. 4 and the plane of Fig. 3): `NetworkParams.at` fills these in.
SWEPT = {"gpe": ("I_app",), "gpe_to_stn": ("g",)}

PARTS = {"stn": CellParams, "gpe": CellParams, "gpe_to_stn": SynapseParams, "stn_to_gpe": SynapseParams}


class IncompleteParameters(ValueError):
    """We don't have a whole parameter set yet."""


def H_inf(theta_H: float, sigma_H: float) -> Fn:
    """The form of the synapse's activation in Park et al. (under Eq. 4): 1/(1 + exp(-(V - theta_H)/sigma_H)). We
    didn't find its two constants, so you give them."""
    return lambda v: 1.0 / (1.0 + np.exp(-(v - theta_H) / sigma_H))


def missing() -> dict[str, tuple[str, ...]]:
    """What `NetworkParams` needs and we don't have."""
    return {part: tuple(f.name for f in fields(cls) if f.name not in PRINTED[part] and f.name not in SWEPT.get(part, ()))
            for part, cls in PARTS.items()}


def network_params() -> NetworkParams:
    """For a panel's `params:`. Stops until every parameter has a source."""
    gaps = missing()
    raise IncompleteParameters(
        f"we have {sum(map(len, PRINTED.values()))} of the parameters, from {SOURCE}; {sum(map(len, gaps.values()))} are missing: "
        + "; ".join(f"{part}: {', '.join(names)}" for part, names in gaps.items()))
