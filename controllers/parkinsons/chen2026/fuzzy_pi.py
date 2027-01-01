"""PI and fuzzy adaptive PI control of DBS frequency (Chen et al. 2026).

`IncrementalPI`       Eq. (3), clamped to 5-150 Hz
`FuzzyAdaptivePI`     the same law, with both gains adjusted at every update by `FuzzyGains`
`FuzzyGains`          a Mamdani fuzzy system: error and its rate in, changes of kp and ki out,
                      with the 49 rules of Table 2

Frequencies are in Hz, times in s. The error is e = reference - beta (Fig. 6). Beta power is in the
paper's units (its reference is 110): `beta_scale` converts the plant's signal to them.

Source: Data Research 10(1):58, doi 10.31058/j.data.2026.10106 (CC BY 4.0), written from the paper
only. What we didn't find in it is a required argument; README.md lists what we use. The paper also
compares a fuzzy controller without PI. We haven't found how it turns its inputs into a frequency,
so we haven't built it. licenses.yaml: `controller.chen2026`.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

F_MIN_HZ, F_MAX_HZ = 5.0, 150.0   # §3.3
F0_HZ = 5.0                       # §4.1, the first frequency
KP0, KI0 = 0.8, 0.05              # §3.3, the initial gains
KP_RANGE, KI_RANGE = (0.3, 1.0), (0.01, 0.1)   # §3.3

SETS = ("NB", "NM", "NS", "Z", "PS", "PM", "PB")
# Table 2: columns are the sets of E, rows those of EC, each cell "dkp(dki)"
_TABLE_2 = """
PB(NB) PB(NB) PM(NB) PM(NM) PS(NM) PS(Z)  Z(Z)
PB(NB) PB(NB) PM(NM) PS(NM) PS(NS) Z(Z)   Z(Z)
PM(NM) PM(NM) PM(NS) PS(NS) Z(Z)   NS(PS) NS(PS)
PM(NM) PS(NS) PS(NS) Z(Z)   NS(PS) NM(PS) NS(PM)
PS(NS) PS(NS) Z(Z)   NS(PS) NS(PS) NM(PM) NS(PM)
Z(Z)   Z(Z)   NS(PS) NM(PM) NM(PM) NM(PB) NB(PB)
Z(Z)   NS(Z)  NS(PM) NM(PM) NM(PB) NB(PB) NB(PB)
"""
_CELLS = [[c.rstrip(")").split("(") for c in row.split()] for row in _TABLE_2.strip().splitlines()]
# index of the output set, [row = EC, column = E]
RULES_KP = np.array([[SETS.index(c[0]) for c in row] for row in _CELLS])
RULES_KI = np.array([[SETS.index(c[1]) for c in row] for row in _CELLS])

Reference = float | Callable[[float], float]


def _z_shape(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """1 below a, 0 above b, two parabolas between (the textbook Z function)."""
    s = np.clip((x - a) / (b - a), 0.0, 1.0)
    return np.where(s < 0.5, 1 - 2 * s**2, 2 * (1 - s) ** 2)


@dataclass(frozen=True)
class MembershipSets:
    """Seven sets on [-limit, limit]: Z-shaped NB, five triangles, S-shaped PB (§3.1).

    The text names the shapes and Fig. 7(a-b) draws their positions, which are required here.
    `nb` is (still 1, first 0), `pb` (last 0, first 1), each triangle (foot, peak, foot).
    """

    limit: float
    nb: tuple[float, float]
    triangles: tuple[tuple[float, float, float], ...]
    pb: tuple[float, float]

    def __post_init__(self):
        if len(self.triangles) != 5:
            raise ValueError("need five triangles: NM, NS, Z, PS, PM")
        if not (self.nb[0] < self.nb[1] and self.pb[0] < self.pb[1]
                and all(a < b < c for a, b, c in self.triangles)):
            raise ValueError("every set's points must increase")

    @classmethod
    def even(cls, limit: float) -> MembershipSets:
        """Peaks evenly spaced over the range, neighbours crossing at 1/2. Our convention."""
        p = np.linspace(-limit, limit, 7).tolist()
        return cls(limit, (p[0], p[1]), tuple(zip(p[:-2], p[1:-1], p[2:])), (p[5], p[6]))

    def grades(self, x) -> np.ndarray:
        """Membership of x in each set, shape (7, *x.shape). x is held inside the range."""
        x = np.clip(np.asarray(x, dtype=float), -self.limit, self.limit)
        tri = [np.maximum(np.minimum((x - a) / (b - a), (c - x) / (c - b)), 0.0) for a, b, c in self.triangles]
        return np.stack([_z_shape(x, *self.nb), *tri, 1.0 - _z_shape(x, *self.pb)])


@dataclass(frozen=True)
class FuzzyGains:
    """(E, EC) -> (dkp, dki): minimum for "and" and implication, maximum over the rules (§3.1).

    `error_range`, `rate_range`: the inputs (paper units, and paper units per s) that reach the edge
    of the input sets. `kp_factor`, `ki_factor`: f3 and f4, which multiply the outputs.
    `defuzzify`: "centroid", or "mom" for the mean of the maxima.
    """

    inputs: MembershipSets
    outputs: MembershipSets
    error_range: float
    rate_range: float
    kp_factor: float
    ki_factor: float
    defuzzify: Literal["centroid", "mom"]
    points: int = 401      # grid over the output range (numerics)

    def __post_init__(self):
        if min(self.error_range, self.rate_range) <= 0:
            raise ValueError("error_range and rate_range must be positive")
        if self.defuzzify not in ("centroid", "mom"):
            raise ValueError("defuzzify must be 'centroid' or 'mom'")
        u = np.linspace(-self.outputs.limit, self.outputs.limit, self.points)
        object.__setattr__(self, "_u", u)
        object.__setattr__(self, "_out", self.outputs.grades(u))

    def _output(self, fire: np.ndarray, rules: np.ndarray) -> float:
        strength = np.array([fire[rules == k].max(initial=0.0) for k in range(7)])
        shape = np.minimum(strength[:, None], self._out).max(axis=0)
        if shape.max() <= 0:
            raise ValueError("no rule fires: the input sets leave a gap")
        w = shape if self.defuzzify == "centroid" else (shape >= shape.max() - 1e-9)
        return float(np.sum(self._u * w) / np.sum(w))

    def __call__(self, error: float, rate: float) -> tuple[float, float]:
        e = self.inputs.grades(error / self.error_range * self.inputs.limit)
        ec = self.inputs.grades(rate / self.rate_range * self.inputs.limit)
        fire = np.minimum(ec[:, None], e[None, :])
        return self.kp_factor * self._output(fire, RULES_KP), self.ki_factor * self._output(fire, RULES_KI)


class IncrementalPI:
    """u(k+1) = u(k) + s {kp [e(k) - e(k-1)] + ki e(k)}, clamped (Eq. 3 and §3.3).

    `output_sign` is s, which way the error moves the frequency: -1, which we use, raises it when beta
    power is above the reference, and +1 lowers it. `update_period_s` is the time between k and k+1.
    Both are required: no default.
    Beta power at an update is the signal's latest sample. u(k) is the clamped frequency, so the
    integral can't wind up. Stimulation starts at `start_s` with `f0_hz`, which holds for one period.
    With kp = ki = 0 this is open-loop DBS at `f0_hz`. `on_settings` can set the pulse.
    """

    def __init__(self, biomarker: SignalNeed, reference: Reference, *, output_sign: int,
                 update_period_s: float, beta_scale: float, kp: float = KP0, ki: float = KI0,
                 f0_hz: float = F0_HZ, start_s: float = 0.0, on_settings: StimCommand = StimCommand()):
        if output_sign not in (1, -1):
            raise ValueError("output_sign must be +1 or -1 (which way the error moves the frequency)")
        if not F_MIN_HZ <= f0_hz <= F_MAX_HZ:
            raise ValueError(f"f0_hz must be in [{F_MIN_HZ}, {F_MAX_HZ}]")
        if on_settings.on is not None or on_settings.frequency_hz is not None:
            raise ValueError("on_settings may not set what the controller sets")
        self.biomarker, self.sign, self.period = biomarker, output_sign, update_period_s
        self.reference = reference if callable(reference) else (lambda t, r=float(reference): r)
        self.beta_scale, self.kp0, self.ki0 = beta_scale, kp, ki
        self.f0, self.start_s, self.on_settings = f0_hz, start_s, on_settings
        ranges = {p: (getattr(on_settings, p.value),) * 2 for p in on_settings.params()}
        ranges[StimParam.FREQUENCY] = (F_MIN_HZ, F_MAX_HZ)
        self.needs = ControllerNeeds(
            signals=(biomarker,),
            stim_params=frozenset({StimParam.ON, StimParam.FREQUENCY}) | on_settings.params(),
            stim_ranges=ranges, control_period_s=update_period_s)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.u, self.kp, self.ki = self.f0, self.kp0, self.ki0
        self._previous: float | None = None
        self._on = False

    def act(self, observation: Observation) -> StimCommand:
        now = observation.t_end_s
        beta = observation.latest(self.biomarker.name)
        if beta is None:
            raise ValueError(f"no {self.biomarker.name!r} sample at {now} s: the controller needs one per update")
        e = self.reference(now) - self.beta_scale * beta
        previous = e if self._previous is None else self._previous
        self._previous = e
        if now < self.start_s - 1e-9:
            return replace(self.on_settings, on=False, frequency_hz=self.f0)
        if self._on:
            self._adapt(e, (e - previous) / self.period)
            raw = self.u + self.sign * (self.kp * (e - previous) + self.ki * e)
            self.u = float(min(max(raw, F_MIN_HZ), F_MAX_HZ))
        self._on = True
        return replace(self.on_settings, on=True, frequency_hz=self.u)

    def _adapt(self, e: float, rate: float) -> None:
        """Plain PI keeps its gains."""


class FuzzyAdaptivePI(IncrementalPI):
    """`IncrementalPI` whose gains follow `fuzzy(E, EC)` and stay in [0.3, 1] and [0.01, 0.1] (§3.3).

    `gain_update`: each change is added to the "initial" gains, or to the "previous" ones.
    `fuzzy_sign`: +1 gives the fuzzy system e and de/dt as defined above, -1 both negated.
    """

    def __init__(self, biomarker: SignalNeed, reference: Reference, *, fuzzy: FuzzyGains,
                 gain_update: Literal["initial", "previous"], fuzzy_sign: int, **kw):
        if gain_update not in ("initial", "previous"):
            raise ValueError("gain_update must be 'initial' or 'previous'")
        if fuzzy_sign not in (1, -1):
            raise ValueError("fuzzy_sign must be +1 or -1")
        self.fuzzy, self.gain_update, self.fuzzy_sign = fuzzy, gain_update, fuzzy_sign
        super().__init__(biomarker, reference, **kw)

    def _adapt(self, e: float, rate: float) -> None:
        dkp, dki = self.fuzzy(self.fuzzy_sign * e, self.fuzzy_sign * rate)
        kp, ki = (self.kp0, self.ki0) if self.gain_update == "initial" else (self.kp, self.ki)
        self.kp = float(np.clip(kp + dkp, *KP_RANGE))
        self.ki = float(np.clip(ki + dki, *KI_RANGE))
