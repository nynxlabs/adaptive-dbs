"""Phase-locked and hybrid stimulation (Weerasinghe et al. 2019, Fig. 1b, Fig. 15 and "Hybrid DBS").

`PhaseLocked` gives one pulse each time the oscillation's phase passes a target phase. `HybridDBS` does that
while the amplitude is at or below a threshold, and gives a high-frequency train while it's above: the
train brings strong tremor down to where, in the paper's model, phase-locked pulses work best.

The paper describes the hybrid rule in words and a drawing. We found no simulation of it there, and no threshold,
pulse rate, intensity or decision interval, so every setting is required and we have nothing to compare a run
with yet. Its third strategy, adaptive DBS (a train above the threshold, nothing below), is
`controllers.parkinsons.baselines.SingleThreshold`.

Source: doi 10.1371/journal.pcbi.1006575 (CC BY 4.0), from its text only; our implementation.
licenses.yaml: `controller.weerasinghe2019`.
"""
from __future__ import annotations

import math

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

_SETS = frozenset({StimParam.FREQUENCY, StimParam.AMPLITUDE, StimParam.ON})
_OFF = StimCommand(on=False)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class PhaseLocked:
    """One pulse of `intensity` in the control period after the phase passes `target_phase_rad`.

    A pulse is one control period at a pulse rate of one per period, so `control_period_s` must be a pulse
    interval the plant can deliver. Phase that drifts backwards through the target gives no pulse.
    """

    def __init__(self, *, target_phase_rad: float, intensity: float, control_period_s: float,
                 phase: SignalNeed = SignalNeed("psi_rad", "rad"), amplitude_units: str | None = None,
                 _more: tuple[SignalNeed, ...] = (), _max_intensity: float = 0.0):
        if not intensity >= 0:
            raise ValueError("intensity can't be negative")
        self.target, self.intensity, self.phase = float(target_phase_rad), float(intensity), phase
        self.pulse = StimCommand(frequency_hz=1.0 / control_period_s, amplitude=self.intensity, on=True)
        self.needs = ControllerNeeds(
            signals=(phase, *_more), stim_params=_SETS, control_period_s=control_period_s,
            stim_ranges={StimParam.AMPLITUDE: (0.0, max(self.intensity, _max_intensity))},
            amplitude_units=amplitude_units)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self._before: float | None = None

    def crossed(self, observation: Observation) -> bool:
        """Whether the phase passed the target since the last call."""
        now = observation.latest(self.phase.name)
        if now is None:
            return False
        before, self._before = self._before, now
        if before is None:
            return False
        moved, since = _wrap(now - before), (now - self.target) % (2 * math.pi)
        return moved > 0 and since < moved

    def act(self, observation: Observation) -> StimCommand:
        return self.pulse if self.crossed(observation) else _OFF


class HybridDBS(PhaseLocked):
    """A train at `train_hz` and `train_intensity` above `threshold`, phase-locked pulses at or below it."""

    def __init__(self, *, threshold: float, train_hz: float, train_intensity: float, target_phase_rad: float,
                 intensity: float, control_period_s: float, amplitude: SignalNeed = SignalNeed("rho", "1"),
                 phase: SignalNeed = SignalNeed("psi_rad", "rad"), amplitude_units: str | None = None):
        if not (train_hz > 0 and train_intensity >= 0 and math.isfinite(threshold)):
            raise ValueError("need train_hz > 0, train_intensity >= 0 and a finite threshold")
        super().__init__(target_phase_rad=target_phase_rad, intensity=intensity, control_period_s=control_period_s,
                         phase=phase, amplitude_units=amplitude_units, _more=(amplitude,),
                         _max_intensity=float(train_intensity))
        self.threshold, self.level = float(threshold), amplitude
        self.train = StimCommand(frequency_hz=float(train_hz), amplitude=float(train_intensity), on=True)

    def act(self, observation: Observation) -> StimCommand:
        crossed = self.crossed(observation)          # keeps following the phase during a train
        level = observation.latest(self.level.name)
        if level is not None and level > self.threshold:
            return self.train
        return self.pulse if crossed else _OFF
