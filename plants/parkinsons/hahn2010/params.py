"""Values from Hahn & McIntyre 2010 (J Comput Neurosci 28:425), with where each is given.

Read as the author manuscript PMC2881193, for facts only. The paper works in NEURON's default units: mV, ms, S/cm^2 for a
cell's own channels, mA/cm^2 for its currents, uS for synapses, nA for injected and synaptic currents, mM.

Constants we didn't find are the fields of `CellSettings` and `InputIntervals`, which have no defaults. README.md lists them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

# § 2.1: the network, in 100 channels of one STN, three GPe and one GPi cell
CHANNELS = 100
N = {"stn": 100, "gpe": 300, "gpi": 100}
# § 2.1: how many cells each cell reaches
FANOUT = {"stn_gpe": 3, "stn_gpi": 4, "gpe_stn": 2, "gpe_gpi": 1, "gpe_gpe": 10}


# ---------------------------------------------------------------- cells (Tables 5-7, and the Appendix for the powers)
@dataclass(frozen=True)
class Gate:
    """A gate's steady state and time constant. `reads` is what moves it: voltage (mV) or calcium.

    steady   half point and slope
    base     ms, the constant part of tau
    sigmoid  ms, half point and slope of tau's sigmoid part, or None
    tail     ms, reference point and slope of tau's exponential part, or None
    """

    steady: tuple[float, float]
    base: float
    sigmoid: tuple[float, float, float] | None = None
    tail: tuple[float, float, float] | None = None
    reads: str = "voltage"


@dataclass(frozen=True)
class Current:
    """Maximal conductance (S/cm^2), the ion whose reversal potential it uses, and its gates with their powers."""

    g: float
    ion: str
    powers: dict[str, int]


@dataclass(frozen=True)
class Cell:
    currents: dict[str, Current]
    gates: dict[str, Gate]


def _sodium_h(size: float) -> Gate:
    return Gate((-45.5, 6.4), 0.0, (size, -50.0, -15.0), (1.0, -50.0, 16.0))


# the T-type calcium gates and the calcium-dependent potassium gate are the same in every cell
_SHARED = {
    "p": Gate((-56.0, -6.7), 5.0, (0.33, -27.0, -10.0), (1.0, -102.0, 15.0)),
    "q": Gate((-85.0, 5.8), 0.0, (400.0, -50.0, -15.0), (1.0, -50.0, 16.0)),
    "r": Gate((1.7e-4, -8e-5), 2.0, reads="calcium"),
}

STN = Cell(
    currents={
        "na": Current(49e-3, "na", {"m": 3, "h": 1}),
        "kdr": Current(57e-3, "k", {"n": 4}),
        "ahp": Current(0.7e-3, "k", {"r": 2}),
        "a": Current(5e-3, "k", {"a": 2, "b": 1}),
        "t": Current(5e-3, "ca", {"p": 2, "q": 1}),
        "l": Current(15e-3, "ca", {"c": 2, "d1": 1, "d2": 1}),
        "leak": Current(0.29e-3, "leak", {}),
    },
    gates={
        **_SHARED,
        "m": Gate((-40.0, -8.0), 0.2, (3.0, -53.0, -0.7)),
        "h": _sodium_h(24.5),
        "n": Gate((-41.0, -14.0), 0.0, (11.0, -40.0, -40.0), (1.0, -40.0, 50.0)),
        "a": Gate((-45.0, -14.7), 1.0, (1.0, -40.0, -0.5)),
        "b": Gate((-90.0, 7.5), 0.0, (200.0, -60.0, -30.0), (1.0, -40.0, 10.0)),
        "c": Gate((-30.6, -5.0), 45.0, (10.0, -27.0, -20.0), (1.0, -50.0, 15.0)),
        "d1": Gate((-60.0, 7.5), 400.0, (500.0, -40.0, -15.0), (1.0, -20.0, 20.0)),
        "d2": Gate((1e-4, 2e-5), 130.0, reads="calcium"),
    },
)

# GPe and GPi cells share one set
PALLIDAL = Cell(
    currents={
        "na": Current(40e-3, "na", {"m": 3, "h": 1}),
        "kdr": Current(4.2e-3, "k", {"n": 4}),
        "ahp": Current(0.1e-3, "k", {"r": 2}),
        "t": Current(6.7e-5, "ca", {"p": 2, "q": 1}),
        "leak": Current(4e-5, "leak", {}),
    },
    gates={
        **_SHARED,
        "m": Gate((-38.0, -7.0), 0.001, (0.1, -53.0, -0.7)),
        "h": _sodium_h(4.5),
        "n": Gate((-42.0, -14.0), 0.0, (2.4, -40.0, -40.0), (1.0, -40.0, 50.0)),
    },
)

# Appendix, calcium
EPS_CA = 337.1
K_CA = 0.2 / EPS_CA
FARADAY = 96485.33212  # C/mol, the physical constant

# ---------------------------------------------------------------- synapses (§ 2.1 and Appendix)
E_AMPA, E_GABA = 0.0, -80.0  # mV
T_RISE = 0.3                 # ms
DELAY = 4.0                  # ms

# Table 1: means over the paper's 25 fitted networks, in the parkinsonian (MPTP) state. We haven't settled whether they already
# include that state's DOPAMINE_FACTOR, so don't multiply by it without deciding that first.
I_EXT = {"stn": 0.0252, "gpe": 0.0425, "gpi": 0.0937}  # nA
STRENGTH = {"stn_gpe": 0.0601, "stn_gpi": 0.0226, "gpe_stn": 0.0125, "gpe_gpe": 0.0017, "gpe_gpi": 0.0131,
            "ctx_stn": 0.0116, "str_gpe": 0.0024, "str_gpi": 0.0028}  # uS

# Appendix, dopamine: the factor on a pathway's strength in each state. We found none for stn_gpi, gpe_gpe and str_gpi.
STATES = ("mptp", "normal")
_LESS = {"mptp": 1.25, "normal": 1.0}
DOPAMINE_FACTOR = {"ctx_stn": _LESS, "str_gpe": _LESS, "gpe_stn": _LESS, "gpe_gpi": _LESS,
                   "stn_gpe": {"mptp": 1.25, "normal": 2.0}}

# ---------------------------------------------------------------- inputs from the cortex and striatum
# § 2.2
INPUTS_PER_CELL = 7
RHYTHM_HZ = 16.0
ACTIVE_MS = (25.0, 5.0)  # mean and SD of an active phase
P_ACTIVE = {"mptp": 0.25, "normal": 0.05}
# Appendix, dopamine: mean background interval between spikes, ms
BACKGROUND_MS = {"ctx_stn": {"mptp": 75.0, "normal": 100.0},
                 "str_gpe": {"mptp": 75.0, "normal": 100.0},
                 "str_gpi": {"mptp": 150.0, "normal": 100.0}}

# ---------------------------------------------------------------- DBS (§ 2.4)
DBS_HZ = 136.0
DBS_P_ACTIVATE = 0.8
DBS_FRACTION = 0.40


def normal_over_mptp(pathway: str) -> float:
    """How much a pathway's strength changes from the MPTP to the normal state.

    1 for the three pathways we found no factor for. A ratio, so it doesn't matter whether `STRENGTH` already includes the
    MPTP factor, which we haven't settled.
    """
    if pathway not in STRENGTH:
        raise ValueError(f"unknown pathway {pathway!r}")
    f = DOPAMINE_FACTOR.get(pathway)
    return f["normal"] / f["mptp"] if f else 1.0


@dataclass(frozen=True)
class CellSettings:
    """Constants of one cell type that we didn't find in the paper. No defaults, on purpose.

    e_na, e_k, e_ca, e_leak  mV        reversal potentials
    cm                       uF/cm^2   membrane capacitance
    area                     um^2      membrane area, which turns nA into mA/cm^2
    """

    e_na: float
    e_k: float
    e_ca: float
    e_leak: float
    cm: float
    area: float

    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, float(getattr(self, f.name)))
        if not all(math.isfinite(getattr(self, f.name)) for f in fields(self)):
            raise ValueError("every constant must be a finite number")
        if self.cm <= 0 or self.area <= 0:
            raise ValueError("cm and area must be positive")


@dataclass(frozen=True)
class InputIntervals:
    """Intervals between an input's spikes that we didn't find in the paper, in ms. No defaults, on purpose.

    The mean background interval is in `BACKGROUND_MS`.
    """

    background_sd: float
    active_mean: float
    active_sd: float

    def __post_init__(self):
        if not all(math.isfinite(getattr(self, f.name)) for f in fields(self)):
            raise ValueError("every interval must be a finite number")
        if self.active_mean <= 0 or self.background_sd < 0 or self.active_sd < 0:
            raise ValueError("the active mean must be positive and the SDs not negative")
