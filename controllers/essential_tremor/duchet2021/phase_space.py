"""One pulse per tremor cycle, timed from phase space or from phase (Duchet et al. 2021).

`PhaseSpaceStim` is the paper's strategy (Algorithm 2). At every step it finds where the state (E, I) is, and
stimulates if a pulse helps now and waiting promises nothing better, with the promise discounted the further
ahead it lies (`discount`, Eq. 5). What a pulse does where comes in as `gamma` (Algorithm 1,
`adapters/amplitude_fields.py`), built from an isostable or a Hilbert amplitude field: the controller is the same.

`PhaseLockedPulse` is its comparison (section 2.4): one pulse per cycle at a fixed phase of the signal.

Both track the cycle by the signal's positive zero-crossings: phase 0 at a crossing, then linear in time at the
rate of the previous cycle. The signal is centred on `centre`, which is required (the paper centres its fields two ways,
and we couldn't find which one its online tracker uses). By default every positive crossing counts, however soon after the last
one, which a noisy signal does a lot; `min_cycle_s` ignores the ones that come sooner than that (ours, off). `threshold`
is the rule of the earlier paper the method is cited to (Duchet et al. 2020, J Math Neurosci 10:4, appendix 7): the signal has to go
from below -threshold to above it, and the crossing is dated halfway. Neither stimulates before it has seen one full cycle. Both need one act per plant step.

Continuous 130 Hz stimulation, the paper's other comparison, is `ContinuousDBS` in `controllers/parkinsons/baselines`.

Source: the paper and its supplement (CC BY 4.0, doi 10.1088/1741-2552/abd90d); our implementation.
"""
from __future__ import annotations

import math

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

MAX_STIM_HZ = 10.0   # section 3.3.2


def discount(elapsed, now: float, period: float, b: float) -> np.ndarray:
    """alpha of Eq. 5 at `elapsed`, seen from `now`; both count from the start of the cycle, `period` is its length.

    1 at `now`, 0 at the end of the cycle; a larger b discounts the future more. Eq. 5 is 0/0 at b = 0 (we take its
    limit, a ratio of logarithms) and divides by zero at the first step of a cycle for b > 0 (limit: 0 for any
    later step). Only ratios of times matter, so any time unit will do.
    """
    s = np.asarray(elapsed, float) / period
    s0 = now / period
    if not 0.0 <= s0 < 1.0:
        raise ValueError("`now` must lie inside the cycle")
    if s0 == 0.0 and b >= 0:
        return np.where(s == 0.0, 1.0, 0.0)
    if b == 0:
        return np.log(s) / math.log(s0)
    return (s ** -float(b) - 1.0) / (s0 ** -float(b) - 1.0)


class CycleTracker:
    """Steps since the last positive zero-crossing (`since`) and the length of the cycle before it (`period`)."""

    def __init__(self, min_steps: int = 0, threshold: float | None = None) -> None:
        if threshold is not None and (min_steps or threshold < 0):
            raise ValueError("a threshold must be >= 0 and replaces the shortest cycle")
        self.min_steps, self.threshold = min_steps, threshold
        self.since: float | None = None    # whole steps, or half steps with a threshold
        self.period: float | None = None
        self._below: int | None = None     # steps since the signal was last below -threshold, if it hasn't been above since
        self._last: float | None = None

    def update(self, x: float) -> bool:
        """Take one centred sample. True if it completes a positive zero-crossing."""
        if self.threshold is not None:
            return self._update_band(x)
        crossed = self._last is not None and self._last < 0.0 <= x
        self._last = x
        if self.since is not None:
            self.since += 1
            crossed = crossed and self.since >= self.min_steps
        if crossed:
            self.period, self.since = self.since, 0
        return crossed

    def _update_band(self, x: float) -> bool:
        """Duchet et al. 2020, Eq. 46: E(n) < -T, E(p) > T, everything between in [-T, T]; dated (n + p) / 2."""
        if self.since is not None:
            self.since += 1
        if self._below is not None:
            self._below += 1
        if x < -self.threshold:
            self._below = 0
        elif x > self.threshold and self._below is not None:
            late = self._below / 2.0
            self.period = None if self.since is None else self.since - late
            self.since, self._below = late, None
            return True
        elif x > self.threshold:
            self._below = None
        return False


class _OnePulse:
    """Shared by both: read the state every step, answer with a one-step pulse or with nothing."""

    def __init__(self, signals: tuple[str, ...], amplitude: float, centre: float, dt_s: float, units: str,
                 min_cycle_s: float, threshold: float | None):
        if amplitude < 0:
            raise ValueError("need amplitude >= 0")
        self.amplitude, self.centre, self.dt_s = float(amplitude), float(centre), dt_s
        self.needs = ControllerNeeds(
            signals=tuple(SignalNeed(s, units, min_rate_hz=1.0 / dt_s) for s in signals),
            stim_params=frozenset({StimParam.AMPLITUDE, StimParam.ON}),
            stim_ranges={StimParam.AMPLITUDE: (0.0, self.amplitude)}, amplitude_units=units, control_period_s=dt_s)
        self._signals, self._min_steps, self._threshold = signals, round(min_cycle_s / dt_s), threshold
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.cycle = CycleTracker(self._min_steps, self._threshold)
        self._done = False   # already stimulated in this cycle

    def act(self, observation: Observation) -> StimCommand:
        x = [observation.latest(s) for s in self._signals]
        if x[0] is None:
            return StimCommand(on=False)
        return StimCommand(amplitude=self.amplitude, on=True) if self.decide(*x) else StimCommand(on=False)


class PhaseSpaceStim(_OnePulse):
    """Algorithm 2.

    `gamma[i, j, k]`: the response k steps ahead from bin (i, j), for pulses of `amplitude`; `first` and `second` are the
    bin centres of `signals`. `b` is the discounting parameter (the paper runs -5, 0.1, 5 and 10).
    """

    def __init__(self, gamma: np.ndarray, first: np.ndarray, second: np.ndarray, *, amplitude: float, b: float,
                 centre: float, dt_s: float, signals: tuple[str, str] = ("E", "I"), units: str = "activity",
                 max_stim_hz: float = MAX_STIM_HZ, min_cycle_s: float = 0.0, threshold: float | None = None):
        self.gamma, self.b = np.asarray(gamma), float(b)
        self._axes = [(float(ax[0]), float(ax[1] - ax[0]), len(ax)) for ax in (first, second)]
        if self.gamma.shape[:2] != (len(first), len(second)):
            raise ValueError("gamma doesn't match its bin centres")
        self.rest = round(1.0 / (max_stim_hz * dt_s))   # N_lim, steps
        super().__init__(tuple(signals), amplitude, centre, dt_s, units, min_cycle_s, threshold)

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self._quiet = self.rest   # steps since the last pulse

    def decide(self, first: float, second: float) -> bool:
        """Algorithm 2 for the state at this step."""
        if self.cycle.update(first - self.centre):
            self._done = False
        self._quiet += 1
        if self._done or self.cycle.period is None or self._quiet < self.rest:
            return False
        p, q = (min(max(round((v - lo) / h), 0), n - 1) for v, (lo, h, n) in zip((first, second), self._axes))
        ahead = self.gamma[p, q]
        if not ahead[0] < 0:
            return False
        if not self._best_now(ahead):
            return False
        self._done, self._quiet = True, 0
        return True

    def _best_now(self, ahead: np.ndarray) -> bool:
        i, n1 = self.cycle.since, self.cycle.period
        if i >= n1:                       # the predicted end of the cycle has passed
            return True
        # k = 2 ... n1 - i + 1; a cycle longer than gamma's period has nothing stored past its end
        later = ahead[1:math.floor(n1 - i) + 1]
        if not np.any(later):
            return True
        alpha = discount(i + 1 + np.arange(len(later)), i, n1, self.b)
        return bool(ahead[0] < np.min(alpha * later))


class PhaseLockedPulse(_OnePulse):
    """Section 2.4: one pulse per cycle, as soon as the tracked phase reaches `phase_rad`.

    If the next crossing comes first, the pulse is given right then (the phase had been underestimated); it counts for
    the cycle that just ended. The paper picks the phase, for each patient model and magnitude, as the best of twelve.
    """

    def __init__(self, phase_rad: float, *, amplitude: float, centre: float, dt_s: float, signal: str = "E",
                 units: str = "activity", min_cycle_s: float = 0.0, threshold: float | None = None):
        self.phase = float(phase_rad) % (2.0 * math.pi)
        super().__init__((signal,), amplitude, centre, dt_s, units, min_cycle_s, threshold)

    def decide(self, x: float) -> bool:
        tracked = self.cycle.period is not None
        if self.cycle.update(x - self.centre):
            missed = tracked and not self._done
            self._done = False
            if missed:
                return True
        if self._done or self.cycle.period is None:
            return False
        if 2.0 * math.pi * self.cycle.since / self.cycle.period < self.phase - 1e-9:
            return False
        self._done = True
        return True
