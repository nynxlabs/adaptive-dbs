"""Closed-loop control of DBS frequency, one update per pulse (Su, Kumaravelu, Wang & Grill 2019).

`PulseTimed`     the timing, which the Zhu et al. 2021 controllers share
`FrequencyPI`    incremental PI, Eq. (8) and (15)

The controller holds the frequency until the current interpulse interval has ended, then reads the beta
power, computes the next frequency and keeps it between 5 and 200 Hz. It ticks every `tick_s` and changes
the frequency at the first tick after a pulse, so pulses from `adapters.PulseClock` come exactly 1/u apart.
We take the error as e = beta - reference, so beta power above the reference raises the frequency: our choice.

The reference is a number or a function of time (s). We didn't find how the paper scales beta power, so the
biomarker's units come with the `SignalNeed` you pass.

Source: Front Neurosci 13:956 (CC BY 4.0), written from the paper only. README.md lists what we chose
ourselves. licenses.yaml: `controller.su2019`.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import replace

from adapters.interface import (
    ControllerNeeds,
    Observation,
    SignalNeed,
    StimCommand,
    StimParam,
    whole_steps,
)
from controllers.parkinsons.baselines.calibration import read_biomarker

F_MIN_HZ, F_MAX_HZ = 5.0, 200.0   # Eq. (15)
F0_HZ = 5.0                       # the first frequency
SU_KP, SU_KI = 0.80, 0.05         # after Eq. (14)
SU_ERROR_LAG_S = 0.008            # e(k-1) is the error 0.008 s before e(k)

Reference = float | Callable[[float], float]


class PulseTimed:
    """One update per pulse: `_law(e, e_lagged, reference, elapsed_s)` gives the unclamped frequency."""

    def __init__(self, biomarker: SignalNeed, reference: Reference, *, start_s: float = 0.0,
                 f0_hz: float = F0_HZ, error_lag_s: float = 0.0, tick_s: float = 0.001,
                 on_settings: StimCommand = StimCommand()):
        if on_settings.on is not None or on_settings.frequency_hz is not None:
            raise ValueError("on_settings may not set what the controller sets")
        if not F_MIN_HZ <= f0_hz <= F_MAX_HZ:
            raise ValueError(f"f0_hz must be in [{F_MIN_HZ}, {F_MAX_HZ}]")
        if not 0 < tick_s < 1.0 / F_MAX_HZ:
            raise ValueError("tick_s must be shorter than the shortest interpulse interval")
        lag = 0 if error_lag_s == 0 else whole_steps(error_lag_s, tick_s)
        if lag is None:
            raise ValueError("error_lag_s must be a whole number of ticks")
        self.biomarker, self.start_s, self.f0 = biomarker, start_s, f0_hz
        self.reference = reference if callable(reference) else (lambda t, r=float(reference): r)
        self.on_settings, self._lag = on_settings, lag
        ranges = {p: (getattr(on_settings, p.value),) * 2 for p in on_settings.params()}
        ranges[StimParam.FREQUENCY] = (F_MIN_HZ, F_MAX_HZ)
        self.needs = ControllerNeeds(
            signals=(biomarker,),
            stim_params=frozenset({StimParam.ON, StimParam.FREQUENCY}) | on_settings.params(),
            stim_ranges=ranges, control_period_s=tick_s)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.u = self.f0
        self._errors: deque[float] = deque(maxlen=self._lag + 1)
        self._pulse: float | None = None   # time of the last pulse; None before the start
        self.updates = 0

    def act(self, observation: Observation) -> StimCommand:
        now = observation.t_end_s
        beta = read_biomarker(observation, self.biomarker)
        if beta is not None:
            self._errors.append(beta - self.reference(now))
        eps = 1e-9
        if now < self.start_s - eps:
            return replace(self.on_settings, on=False, frequency_hz=self.f0)
        if self._pulse is None:
            self._pulse = now              # the first pulse, at f0
        elif now > self._pulse + 1.0 / self.u + eps and self._errors:
            interval = 1.0 / self.u        # that interval's closing pulse is out: set the next one
            self._pulse += interval
            raw = self._law(self._errors[-1], self._errors[0], self.reference(now), interval)
            self.u = float(min(max(raw, F_MIN_HZ), F_MAX_HZ))
            self.updates += 1
        return replace(self.on_settings, on=True, frequency_hz=self.u)

    def _law(self, e: float, e_lagged: float, reference: float, elapsed_s: float) -> float:
        raise NotImplementedError


class FrequencyPI(PulseTimed):
    """Su et al. 2019, Eq. (8): u(k) = u(k-1) + kp [e(k) - e(k-1)] + ki e(k), clamped (Eq. 15).

    e(k-1) is the error 0.008 s earlier, not the one at the previous update. u(k-1) is the clamped
    frequency, so the integral can't wind up. With kp = ki = 0 this is open-loop DBS at `f0_hz`.
    We didn't find the pulse's amplitude or width: give them in `on_settings`, or leave the plant's.
    """

    def __init__(self, biomarker: SignalNeed, reference: Reference, *, kp: float = SU_KP,
                 ki: float = SU_KI, error_lag_s: float = SU_ERROR_LAG_S, **kw):
        self.kp, self.ki = kp, ki
        super().__init__(biomarker, reference, error_lag_s=error_lag_s, **kw)

    def _law(self, e, e_lagged, reference, elapsed_s):
        return self.u + self.kp * (e - e_lagged) + self.ki * e
