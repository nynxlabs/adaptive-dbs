"""A lookup table standing in for a brain model: DBS frequency in, one biomarker value out.

**Not a brain model.** Tian et al. 2024 (Front Netw Physiol 4:1356653, CC BY 4.0) print their
model's output z(u), the summed EMG power over 2-200 Hz (mV^2), at 14 DBS frequencies (supplement
Table 3). `TablePlant.tian2024()` returns those values, with straight lines between them (our choice).
There is no memory and no noise, so it only suits tests of a frequency controller. The seed does nothing.
licenses.yaml: `plant.tian2024_table`.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from adapters.interface import (
    Observation,
    PlantCapabilities,
    SignalSpec,
    StepResult,
    StimCommand,
    StimCommandError,
    StimLimits,
    StimState,
    whole_steps,
)
from adapters.pulses import PulseClock

# supplement Table 3, u in Hz and z in 1e-4 mV^2
U_HZ = (0, 10, 25, 40, 50, 65, 80, 100, 120, 130, 140, 160, 180, 200)
Z_1E4_MV2 = (11.31, 11.66, 9.53, 8.94, 8.45, 6.10, 5.29, 4.65, 3.63, 3.21, 3.11, 2.59, 2.60, 2.53)
SIGNAL = "emg_power"


class TablePlant:
    """One sample of `emg_power` per `step_s`: the table at the frequency in force."""

    def __init__(self, u_hz: Sequence[float], z_mv2: Sequence[float], *, step_s: float, seed: int = 0):
        self.u, self.z = np.asarray(u_hz, float), np.asarray(z_mv2, float)
        if self.u.shape != self.z.shape or len(self.u) < 2 or np.any(np.diff(self.u) <= 0):
            raise ValueError("need as many outputs as frequencies, with frequencies increasing")
        self.seed, self.step_s = seed, step_s
        # amplitude and pulse width are placeholders: only the frequency matters here
        self.capabilities = PlantCapabilities(
            stim=StimLimits(frequency_hz=(float(self.u[0]), float(self.u[-1]))),
            signals=(SignalSpec(SIGNAL, "mV^2", 1.0 / step_s, "printed system output, interpolated"),),
            min_step_s=step_s, initial_stim=StimState(float(self.u[0]), 1.0, 1.0, on=True))
        self._clock = PulseClock()
        self.reset()

    @classmethod
    def tian2024(cls, step_s: float = 20.0, seed: int = 0) -> TablePlant:
        return cls(U_HZ, np.array(Z_1E4_MV2) * 1e-4, step_s=step_s, seed=seed)

    def reset(self, seed: int | None = None) -> Observation:
        self.seed = self.seed if seed is None else seed
        self._stim, self._n = self.capabilities.initial_stim, 0
        self._clock.reset()
        return self._observe(0, np.zeros(0))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, self.step_s)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self.step_s} s")
        if problems := self.capabilities.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim, start = self._stim.apply(command), self._n
        self._n += n
        z = np.full(n, np.interp(self._stim.frequency_hz, self.u, self.z))
        pulses = self._clock.pulses(start * self.step_s, self._n * self.step_s, self._stim)
        return StepResult(self._observe(start, z), pulses, self._stim)

    def _observe(self, start: int, z: np.ndarray) -> Observation:
        spec = self.capabilities.signals[0]
        return Observation(start * self.step_s, self._n * self.step_s, {SIGNAL: z}, {SIGNAL: spec})
