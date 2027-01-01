"""Parameters of the resonance and feedback models of Pavlides, Hogan & Bogacz 2015 (PLOS Comput Biol
11:e1004609).

Each value cites the table, caption or section it comes from. Units: rates and constant inputs spk/s,
times ms, weights dimensionless. Subscripts run source then target, as in the paper: w_GS is GPe to STN.

The fifteen fitted parameters have no defaults. The caption of Fig. 3 prints two complete sets, one for
panel A and one for panel C (`CAPTION_A`, `CAPTION_C`); `resonance()` and `feedback()` return one each.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

# The fifteen fitted parameters (Models, Fitting), in the order the fit uses them.
FITTED = ("w_SG", "w_GS", "w_CS", "w_SC", "w_GG", "w_CC", "C", "Str",
          "T_CC", "tau_E", "tau_I", "B_E", "B_I", "M_E", "M_I")


@dataclass(frozen=True)
class Params:
    # --- fitted, so required (the caption of Fig. 3 prints two sets)
    w_SG: float   # STN -> GPe
    w_GS: float   # GPe -> STN (inhibitory)
    w_CS: float   # cortex E -> STN
    w_SC: float   # STN -> cortex E (net inhibitory); 0 in the resonance model (Models, Description of the model)
    w_GG: float   # GPe -> GPe (inhibitory)
    w_CC: float   # E -> I and I -> E (the same weight in Eq. 1)
    C: float      # constant input to E
    Str: float    # constant striatal inhibition of the GPe
    T_CC: float
    tau_E: float
    tau_I: float
    B_E: float
    B_I: float
    M_E: float
    M_I: float
    # --- Table 1
    T_SG: float = 6.0
    T_GS: float = 6.0
    T_GG: float = 4.0
    T_CS: float = 5.5
    T_SC: float = 21.5
    tau_S: float = 12.8
    tau_G: float = 20.0
    M_S: float = 300.0
    B_S: float = 10.0
    M_G: float = 400.0
    B_G: float = 20.0
    # Constant input to the STN that stands in for the cortex when w_CS is blocked (Models, Fitting)
    C_adj: float = 0.0

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)


# The two sets as the caption of Fig. 3 prints them, for panel A and panel C
CAPTION_A = dict(w_SG=4.87, w_GS=1.33, w_CS=9.98, w_SC=8.93, w_GG=0.53, w_CC=6.17, C=172.18, Str=8.46,
                 T_CC=4.65, tau_E=11.59, tau_I=13.02, B_E=17.85, B_I=9.87, M_E=75.77, M_I=205.72)
CAPTION_C = dict(w_SG=2.56, w_GS=3.22, w_CS=6.60, w_SC=0.00, w_GG=0.90, w_CC=3.08, C=277.94, Str=40.51,
                 T_CC=7.74, tau_E=11.69, tau_I=10.45, B_E=3.62, B_I=7.18, M_E=71.77, M_I=276.39)

# Which set each model gets. "by_w_SC" (our choice): the resonance model, defined by w_SC = 0 (Models,
# Description of the model), gets the set with w_SC = 0, and the feedback model the other.
# "by_panel": panel A's set is the resonance model's and panel C's the feedback model's.
ASSIGNMENTS = ("by_w_SC", "by_panel")


def resonance(assignment: str = "by_w_SC") -> Params:
    """The resonance model with one of the two printed sets."""
    return Params(**{"by_w_SC": CAPTION_C, "by_panel": CAPTION_A}[_checked(assignment)])


def feedback(assignment: str = "by_w_SC") -> Params:
    """The feedback model with the other printed set."""
    return Params(**{"by_w_SC": CAPTION_A, "by_panel": CAPTION_C}[_checked(assignment)])


def _checked(assignment: str) -> str:
    if assignment not in ASSIGNMENTS:
        raise ValueError(f"assignment must be one of {ASSIGNMENTS}, not {assignment!r}")
    return assignment
