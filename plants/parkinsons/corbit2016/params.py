"""The constants our parts of Corbit, Whalen, Zitelli, Crilly, Rubin & Gittis (2016), J Neurosci 36:5556, use.

Voltages in mV, times in ms, conductances in mS/cm2. "Methods" is the section on the network model, unless it says otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isclose

N_CELLS = {"FSI": 8, "GPe": 8, "MSN": 40}  # Methods

V_CL = -80.0  # Eq. 2
V_CAT = 0.0  # Methods, the excitatory current
OSC_AMPLITUDE = 0.01  # Eq. 3, scales the sine and the noise alike
NOISE_SCALE = 2.0  # Eq. 3, the noise follows a Laplace distribution of this scale

SYNC_BIN_MS = 15.0  # Methods, Model analysis
SYNC_WINDOW_MS, SYNC_OTHERS = 10.0, 3  # Methods, Model analysis

RELEASE = 2.0  # a, the same for every connection (Table 2). Our choice: a and b are rates, in 1/ms


@dataclass(frozen=True)
class Synapse:
    """One connection (Table 2). `*_depleted` is its value without dopamine, where that differs."""

    probability: float
    g: float
    b: float
    a: float = RELEASE
    probability_depleted: float | None = None
    g_depleted: float | None = None

    def in_degree(self, n_pre: int, depleted: bool = False) -> int:
        """Inputs per receiving cell: the probability times the size of the sending group (Methods)."""
        p = self.probability_depleted if depleted and self.probability_depleted is not None else self.probability
        k = round(p * n_pre)
        if not isclose(k, p * n_pre, abs_tol=1e-9):
            raise ValueError(f"{p} of {n_pre} cells is not a whole number")
        return k

    def conductance(self, depleted: bool = False) -> float:
        return self.g_depleted if depleted and self.g_depleted is not None else self.g


INPUTS: dict[str, dict[str, Synapse]] = {  # INPUTS[receiving][sending], values from Table 2
    "FSI": {"FSI": Synapse(0.625, g=0.05, b=0.19), "GPe": Synapse(0.375, g=0.12, b=0.23)},
    "GPe": {"GPe": Synapse(0.25, g=0.1, b=0.08), "MSN": Synapse(0.375, g=0.07, b=0.08)},
    "MSN": {"FSI": Synapse(0.375, g=0.15, b=0.13, probability_depleted=0.75), "MSN": Synapse(0.35, g=0.09, b=0.1)},
}
GPE_TO_MSN = Synapse(0.375, g=0.003, b=0.12, g_depleted=0.01)  # Table 2; the paper adds it only in some runs
