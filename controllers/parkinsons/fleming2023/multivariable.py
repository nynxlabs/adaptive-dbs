"""Supervised amplitude control with a second loop on pulse duration (Fleming, Senneff & Lowery 2023).

Every 20 ms a supervisor reads the EMG level and picks one of two PI controllers of DBS amplitude:

    EMG ARV above its threshold (moving)  -> the beta controller, on the STN LFP's beta ARV
    otherwise (at rest)                   -> the tremor controller, on the force's tremor ARV

On a switch the amplitude first ramps down at the maximum tolerable rate, then the next controller
starts. A slower PI loop (every 200 ms) compares the mean amplitude of the last 1000 ms with an
amplitude limit and lengthens the pulse when it's above, so the amplitude loop can come back down.

Each PI follows Eq. (1), u = u_bias + Kp (e + (1/Ti) integral of e), on the normalized error
e = (biomarker - target) / target, bounded, with conditional integration.

Source: J Neural Eng 20:056029 (CC BY 4.0), §2.1-2.2, Eq. (1), Tables 1-2; written from the paper
only. We didn't find the EMG threshold, so it's a required argument. Our own choices: the ramp ends
at 0 mA, a controller starts with a zero integral when it takes over, integration pauses at a bound
only while the error pushes past it, and until 1000 ms have passed the mean covers the calls so far.
licenses.yaml: `controller.fleming2023`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam
from controllers.parkinsons.baselines.calibration import read_biomarker
from controllers.parkinsons.baselines.pi import PIController

CONTROL_PERIOD_S = 0.02           # §2.1.1; Table 1
FREQUENCY_HZ = 130.0              # §2.3
AMPLITUDE_RANGE_MA = (0.0, 3.0)   # Table 1
RAMP_S = 0.25                     # §2.2: from the lower to the upper bound
PULSE_RANGE_MS = (0.060, 0.120)   # Table 2; the bias is the lower bound
SISE_EVERY_CALLS = 10             # Table 2 (200 ms); §4.4
SISE_WINDOW_CALLS = 50            # §2.1.2 (1000 ms)
SISE_TI_S = 1.2                   # Table 2
SISE_KP_US = {2.25: 43.4, 1.50: 28.1, 1.25: 25.2}  # Table 2: amplitude limit (mA) -> Kp (us)

BETA_ARV = SignalNeed("beta_arv", "uV")       # 22-30 Hz LFP, mean rectified value over 100 ms
TREMOR_ARV = SignalNeed("tremor_arv", "a.u.")  # 4-6 Hz force, over 500 ms
MEAN_AMPLITUDE = SignalNeed("mean_amplitude", "mA")  # worked out here, not read from the circuit


@dataclass(frozen=True)
class PISettings:
    target: float
    kp: float     # output units per unit of normalized error
    ti_s: float


BETA = PISettings(target=0.5, kp=0.11, ti_s=0.2)     # Table 1, bradykinesia/rigidity
TREMOR = PISettings(target=15.0, kp=0.63, ti_s=1.0)  # Table 1, tremor


def _pi(need: SignalNeed, s: PISettings, param: StimParam, bounds: tuple[float, float],
        period_s: float) -> PIController:
    """Eq. (1) as a `PIController`, whose gains act on the raw error: divide them by the target."""
    return PIController(need, s.target, param=param, kp=s.kp / s.target,
                        ki=s.kp / (s.ti_s * s.target), u_min=bounds[0], u_max=bounds[1],
                        u0=bounds[0], control_period_s=period_s)


class MultivariableController:
    """The paper's supervisor and dual-parameter controller. See the module docstring.

    `emg_threshold` is in the units of `emg` (a signal holding the EMG's mean rectified value over
    the last 500 ms). `amplitude_limit_mA` is one of Table 2's limits, or None to leave the second
    loop off (60 us throughout). `only` = "beta" or "tremor" runs that controller alone, the
    paper's comparison without a supervisor; the EMG isn't read then.
    """

    def __init__(self, *, emg: SignalNeed | None = None, emg_threshold: float | None = None,
                 amplitude_limit_mA: float | None = None, only: str | None = None):
        if only not in (None, "beta", "tremor"):
            raise ValueError("only must be None, 'beta' or 'tremor'")
        if only is None and (emg is None or emg_threshold is None):
            raise ValueError("the supervisor needs emg and emg_threshold (we didn't find the paper's threshold)")
        if amplitude_limit_mA is not None and amplitude_limit_mA not in SISE_KP_US:
            raise ValueError(f"there are gains for amplitude limits {sorted(SISE_KP_US)} mA only (Table 2)")
        self.emg, self.emg_threshold, self.only = emg, emg_threshold, only
        self.bank = {"beta": _pi(BETA_ARV, BETA, StimParam.AMPLITUDE, AMPLITUDE_RANGE_MA, CONTROL_PERIOD_S),
                     "tremor": _pi(TREMOR_ARV, TREMOR, StimParam.AMPLITUDE, AMPLITUDE_RANGE_MA,
                                   CONTROL_PERIOD_S)}
        self.sise = None
        if amplitude_limit_mA is not None:
            s = PISettings(amplitude_limit_mA, SISE_KP_US[amplitude_limit_mA] / 1000.0, SISE_TI_S)
            self.sise = _pi(MEAN_AMPLITUDE, s, StimParam.PULSE_WIDTH,
                            PULSE_RANGE_MS, CONTROL_PERIOD_S * SISE_EVERY_CALLS)
        signals = {None: (BETA_ARV, TREMOR_ARV, emg), "beta": (BETA_ARV,), "tremor": (TREMOR_ARV,)}[only]
        self.needs = ControllerNeeds(
            signals=signals,
            stim_params=frozenset({StimParam.ON, StimParam.FREQUENCY, StimParam.AMPLITUDE,
                                   StimParam.PULSE_WIDTH}),
            stim_ranges={StimParam.FREQUENCY: (FREQUENCY_HZ,) * 2, StimParam.AMPLITUDE: AMPLITUDE_RANGE_MA,
                         StimParam.PULSE_WIDTH: PULSE_RANGE_MS},
            amplitude_units="mA", control_period_s=CONTROL_PERIOD_S)
        self.reset(0)

    def reset(self, seed: int) -> None:
        for c in (*self.bank.values(), *([self.sise] if self.sise else [])):
            c.reset(seed)
        self.active: str | None = self.only  # None: no controller has started yet
        self.ramping = False
        self.amplitude = AMPLITUDE_RANGE_MA[0]
        self.pulse_width = PULSE_RANGE_MS[0]
        self._recent: deque[float] = deque(maxlen=SISE_WINDOW_CALLS)
        self._calls = 0

    def act(self, observation: Observation) -> StimCommand:
        # the second loop reads the amplitudes delivered up to now
        if self.sise is not None and self._calls and self._calls % SISE_EVERY_CALLS == 0:
            mean = Observation(observation.t_start_s, observation.t_end_s,
                               {MEAN_AMPLITUDE.name: np.array([np.mean(self._recent)])}, {})
            self.pulse_width = self.sise.act(mean).pulse_width_ms
        self._calls += 1

        wanted = self._supervise(observation)
        if self.active is None:
            self.active = wanted
        if wanted != self.active and not self.ramping:
            self.ramping = True
        if self.ramping:
            lo, hi = AMPLITUDE_RANGE_MA
            self.amplitude = max(lo, self.amplitude - (hi - lo) * CONTROL_PERIOD_S / RAMP_S)
            if self.amplitude <= lo:  # down: the selected controller starts at the next call
                self.ramping, self.active = False, wanted
                self.bank[wanted].reset(0)
        else:
            self.amplitude = self.bank[self.active].act(observation).amplitude
        self._recent.append(self.amplitude)
        return StimCommand(frequency_hz=FREQUENCY_HZ, amplitude=self.amplitude,
                           pulse_width_ms=self.pulse_width, on=True)

    def _supervise(self, observation: Observation) -> str:
        if self.only is not None:
            return self.only
        level = read_biomarker(observation, self.emg)
        if level is None:  # no sample yet: stay with the current controller, rest at the start
            return self.active or "tremor"
        return "beta" if level > self.emg_threshold else "tremor"
