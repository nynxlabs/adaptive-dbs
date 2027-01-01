"""The single-threshold rule of Little et al. 2013, and the same rule on both sides (Little et al. 2016).

**A port, not a replication:** the rule was tested in people. Here it runs on simulated circuits, so nothing it
does here reproduces, or fails to reproduce, a clinical result.

The constants are printed values. What the papers leave to the clinician, or what we didn't find, is a required
argument. `adapters.clinical_lfp` computes the beta value the rule reads. licenses.yaml: `controller.little2013`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace

from adapters.interface import Observation, SignalNeed, StimCommand, StimParam, whole_steps
from controllers.parkinsons.baselines.threshold import SingleThreshold

SMOOTHING_S = 0.4              # the moving average of the beta readout
RAMP_S = 0.25                  # up and down, linear
ONSET_DELAY_S = (0.030, 0.040)  # from the crossing to stimulation
FREQUENCY_HZ = 130.0
PULSE_WIDTH_MS = 0.1
TARGET_TIME_ON = 0.5           # the threshold is set for about this share of the time
THRESHOLD_OVER_MEAN = 1.039    # the average threshold over the mean beta


class RampedThreshold(SingleThreshold):
    """`amplitude` while beta is above `threshold`, 0 below it, with linear `ramp_s` ramps at onset and offset,
    `delay_s` after the crossing.

    The crossing test is `SingleThreshold`'s. Ours: a crossing in the middle of a ramp turns the ramp round where
    it is, at the same slope, and the delay applies to both edges (we found it for onsets only). `delay_s` and
    `ramp_s` have no default because they must fit the control period.
    """

    def __init__(self, biomarker: SignalNeed, threshold: float, *, amplitude: float, ramp_s: float,
                 delay_s: float, control_period_s: float, on_settings: StimCommand = StimCommand()):
        if amplitude <= 0:
            raise ValueError("amplitude must be positive")
        if on_settings.amplitude is not None:
            raise ValueError("on_settings may not set the amplitude")
        delay = 0 if delay_s == 0 else whole_steps(delay_s, control_period_s)
        if delay is None:
            raise ValueError(f"delay {delay_s} s isn't a whole number of {control_period_s} s control periods")
        if ramp_s < 0:
            raise ValueError("ramp_s must be >= 0")
        self.amplitude, self.ramp_s, self.delay_s, self.delay_steps = float(amplitude), ramp_s, delay_s, delay
        self.slope = 1.0 if ramp_s == 0 else min(1.0, control_period_s / ramp_s)
        super().__init__(biomarker, threshold, on_settings=on_settings, control_period_s=control_period_s)
        self.needs = replace(self.needs, stim_params=self.needs.stim_params | {StimParam.AMPLITUDE},
                             stim_ranges={**self.needs.stim_ranges, StimParam.AMPLITUDE: (0.0, self.amplitude)})

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self.level = 0.0                                          # ramp position, 0 to 1
        self._pending = deque([False] * self.delay_steps)

    def act(self, observation: Observation) -> StimCommand:
        super().act(observation)                                  # updates self.on, the trigger
        self._pending.append(self.on)
        step = self.slope if self._pending.popleft() else -self.slope
        self.level = min(max(self.level + step, 0.0), 1.0)
        if self.level < 1e-9:                                     # rounding left over from the ramp
            self.level = 0.0
        return replace(self.on_settings, on=self.level > 0, amplitude=self.amplitude * self.level)


class Bilateral:
    """Little et al. 2016: one controller per side, each on its own beta, threshold and amplitude. Takes and
    returns a (left, right) pair.

    Our circuits model one side. Two of them share nothing, so a bilateral run is then two separate runs; this
    only adds something on a circuit with both sides.
    """

    def __init__(self, left, right):
        if left is right:
            raise ValueError("each side needs its own controller")
        self.left, self.right = left, right

    def reset(self, seeds: tuple[int, int]) -> None:
        self.left.reset(seeds[0])
        self.right.reset(seeds[1])

    def act(self, observations: tuple[Observation, Observation]) -> tuple[StimCommand, StimCommand]:
        return self.left.act(observations[0]), self.right.act(observations[1])


def shared_band(peak_left_hz: float, peak_right_hz: float, half_width_hz: float) -> tuple[float, float]:
    """One filter for both sides that holds both beta peaks (Little et al. 2016): (centre, half width). The
    centre is the midpoint, which is ours; a half width that leaves a peak out is refused."""
    centre = (peak_left_hz + peak_right_hz) / 2
    if abs(peak_left_hz - centre) > half_width_hz:
        raise ValueError(f"+-{half_width_hz} Hz around {centre} Hz doesn't hold both peaks")
    return centre, half_width_hz
