"""Open-loop stimulation that switches on and off at set times.

The on/off sessions and the bursts after them are protocols of Sermon, Wiest, Tan, Denison & Duchet
2024 (Neurobiol Dis 199:106565, CC BY 4.0, §2.7 and §3.5), from the paper only. licenses.yaml:
`controller.sermon2024`.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from adapters.interface import ControllerNeeds, Observation, StimCommand, StimParam

from controllers.parkinsons.baselines.calibration import DEFAULT_CONTROL_PERIOD_S


class ScheduledDBS:
    """Fixed settings, on during `windows_s` (start, end pairs in seconds, in order) and off otherwise.

    Edges must fall on control periods, since that's when a controller acts.
    """

    def __init__(self, windows_s: Sequence[tuple[float, float]], frequency_hz: float,
                 amplitude: float | None = None, control_period_s: float = DEFAULT_CONTROL_PERIOD_S):
        self.windows = []
        for a, b in windows_s:
            edges = [round(t / control_period_s) for t in (a, b)]
            if any(not math.isclose(k * control_period_s, t, abs_tol=1e-9) for k, t in zip(edges, (a, b))):
                raise ValueError(f"window ({a}, {b}) s doesn't fall on {control_period_s} s control periods")
            if edges[0] >= edges[1] or (self.windows and edges[0] < self.windows[-1][1]):
                raise ValueError("windows must be in order, without overlap")
            self.windows.append(edges)
        self.command = StimCommand(frequency_hz=frequency_hz, amplitude=amplitude, on=True)
        ranges = {p: (getattr(self.command, p.value),) * 2 for p in self.command.params() if p is not StimParam.ON}
        self.needs = ControllerNeeds(signals=(), stim_params=self.command.params(), stim_ranges=ranges,
                                     control_period_s=control_period_s)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self._k = self._w = 0

    def act(self, observation: Observation) -> StimCommand:
        k, self._k = self._k, self._k + 1
        while self._w < len(self.windows) and k >= self.windows[self._w][1]:
            self._w += 1
        on = self._w < len(self.windows) and k >= self.windows[self._w][0]
        return self.command if on else StimCommand(on=False)


def burst_windows(start_s: float, n_bursts: int, every_s: float, n_pulses: int, frequency_hz: float,
                  control_period_s: float) -> list[tuple[float, float]]:
    """Windows that each let out `n_pulses`, one every `every_s`: 10 pulses at 130 Hz each second in
    the paper (§3.5). A window ends on a control period after its last pulse and before the next."""
    k = math.floor((n_pulses - 1) / frequency_hz / control_period_s) + 1
    if k * control_period_s > n_pulses / frequency_hz:
        raise ValueError("the control period is too long to stop after the last pulse")
    return [(start_s + i * every_s, start_s + i * every_s + k * control_period_s) for i in range(n_bursts)]
