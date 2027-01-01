"""PI control of a signed stimulation amplitude, after Olumuyiwa & Kumar (2025), Eq. 12.

Once per stimulation cycle, with the measured rate y and e = target - y:

    u = K_c e + (K_c / tau_I) sum(e) dt + (1 / tau_R) sum(A - u) dt,    A = u clipped to the limits

A positive amplitude desynchronizes and is given at one frequency, a negative one synchronizes at another. K_c is
negative, since more desynchronizing amplitude lowers the inhibitory rate.

The sign of the error is our choice, and goes with the negative K_c. We didn't find the unit of time in the integrals, so `dt` is
required: one cycle in the units of tau_I and tau_R (1 if they count cycles, 6 if they are seconds). In our version the reset
term settles only for dt < 2 tau_R: see tests/test_olumuyiwa2025_controller.py.
licenses.yaml: `controller.olumuyiwa2025`.
"""
from __future__ import annotations

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

RATE = SignalNeed("i_rate", "Hz")
WEIGHT = SignalNeed("ei_weight", "mV")


class TwoWayPI:
    """`frequencies_hz` is (desynchronizing, synchronizing). `tau_r=None` leaves the reset term out, so the output is
    only clipped. `start_cycle`: cycles without stimulation first. `stop_below_mv`: off for good once the mean E-to-I
    weight is under it; only a simulation has that signal."""

    def __init__(self, *, target_hz: float, k_c: float, tau_i: float, dt: float, limits_mv: tuple[float, float],
                 frequencies_hz: tuple[float, float], control_period_s: float, tau_r: float | None = None,
                 start_cycle: int = 0, stop_below_mv: float | None = None):
        if k_c >= 0:
            raise ValueError("k_c must be negative: a positive amplitude lowers the rate")
        if min(tau_i, dt, control_period_s) <= 0 or (tau_r is not None and tau_r <= 0):
            raise ValueError("time constants and steps must be positive")
        if not limits_mv[0] <= 0 <= limits_mv[1]:
            raise ValueError("the limits must hold zero")
        self.target, self.k_c, self.tau_i, self.tau_r, self.dt = target_hz, k_c, tau_i, tau_r, dt
        self.limits, self.frequencies = limits_mv, frequencies_hz
        self.start_cycle, self.stop_below = start_cycle, stop_below_mv
        self.needs = ControllerNeeds(
            signals=(RATE,) if stop_below_mv is None else (RATE, WEIGHT),
            stim_params=frozenset({StimParam.AMPLITUDE, StimParam.FREQUENCY, StimParam.ON}),
            stim_ranges={StimParam.AMPLITUDE: limits_mv,
                         StimParam.FREQUENCY: (min(frequencies_hz), max(frequencies_hz))},
            amplitude_units="mV", control_period_s=control_period_s)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.integral = self.correction = 0.0
        self.cycle, self.stopped = 0, False

    def act(self, observation: Observation) -> StimCommand:
        cycle, self.cycle = self.cycle, self.cycle + 1
        rate = observation.latest(RATE.name)
        if self.stop_below is not None and cycle > self.start_cycle:
            weight = observation.latest(WEIGHT.name)
            self.stopped |= weight is not None and weight < self.stop_below
        if rate is None or cycle < self.start_cycle or self.stopped:
            return StimCommand(on=False)
        amplitude = self.update(self.target - rate)
        return StimCommand(on=amplitude != 0, amplitude=amplitude, frequency_hz=self.frequencies[amplitude < 0])

    def update(self, error: float) -> float:
        self.integral += self.k_c / self.tau_i * error * self.dt
        u = self.k_c * error + self.integral + self.correction
        amplitude = min(max(u, self.limits[0]), self.limits[1])
        if self.tau_r is not None:
            self.correction += (amplitude - u) * self.dt / self.tau_r
        return amplitude
