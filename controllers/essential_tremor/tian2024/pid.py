"""PID control of DBS frequency (Tian et al. 2024, Eq. 10).

With error e = biomarker - target (too much biomarker raises the frequency), every period dt:

    u_next = Kp e + Ki (sum of e so far) dt + Kd (e - previous e) / dt,   kept within [u_min, u_max]

Times in the gains are in **minutes**, as printed: Kp in Hz/mV^2, Ki in Hz/(mV^2 min), Kd in Hz min/mV^2.
Unlike `PIController` in the shared baselines, there is no offset term: once the first error is in, the frequency comes from errors only.

The law, gains, period and limits are in the paper (§ 2.4, 3.6, supplement note). We didn't find these two, so they're
required arguments: the first frequency `u0`, and `error_sum`, what the sum does while the
frequency sits at a limit: "keep" adds every error, as Eq. 10 is written; "hold" skips an error that
pushes further past the limit. The first derivative is 0, since there is no earlier error (our choice).
licenses.yaml: `controller.tian2024`.
"""
from __future__ import annotations

from typing import Literal

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam
from controllers.parkinsons.baselines.calibration import read_biomarker


class FrequencyPID:
    def __init__(self, biomarker: SignalNeed, target: float, *, kp: float, ki: float, kd: float, u0: float,
                 u_min: float, u_max: float, control_period_s: float, error_sum: Literal["keep", "hold"]):
        if not u_min <= u0 <= u_max:
            raise ValueError("need u_min <= u0 <= u_max")
        if error_sum not in ("keep", "hold"):
            raise ValueError("error_sum must be 'keep' or 'hold'")
        self.biomarker, self.target = biomarker, target
        self.kp, self.ki, self.kd, self.u0, self.u_min, self.u_max = kp, ki, kd, u0, u_min, u_max
        self.dt_min, self.error_sum = control_period_s / 60.0, error_sum
        self.needs = ControllerNeeds(signals=(biomarker,), stim_params=frozenset({StimParam.FREQUENCY}),
                                     stim_ranges={StimParam.FREQUENCY: (u_min, u_max)},
                                     control_period_s=control_period_s)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.u, self.total, self.previous = self.u0, 0.0, None

    def act(self, observation: Observation) -> StimCommand:
        z = read_biomarker(observation, self.biomarker)
        if z is not None:
            self.u = self._update(z - self.target)
        return StimCommand(frequency_hz=self.u)

    def _update(self, e: float) -> float:
        change = 0.0 if self.previous is None else e - self.previous
        self.previous = e
        total = self.total + e
        raw = self.kp * e + self.ki * total * self.dt_min + self.kd * change / self.dt_min
        past_limit = (raw > self.u_max and e > 0) or (raw < self.u_min and e < 0)
        if self.error_sum == "keep" or not past_limit:
            self.total = total
        return min(max(raw, self.u_min), self.u_max)
