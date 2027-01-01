"""The network with this paper's stimuli behind the shared `Plant` interface.

`waveform` picks how a command reaches the STN cells (Fig. 8, § Pulsatile feedback protocols):

- "smooth": the current itself, Istim = amplitude, held for one plant step (4/13 ms);
- "A".."D": charge-balanced biphasic pulses at 130 Hz, a short phase of PW and a long one of 10 PW
  at a tenth of its size. The amplitude is the feedback signal at the pulse onset, Istim(tp), given
  to the short phase (A, B) or the long one (C, D); the other phase has the opposite sign.

      A  short +I,       then long -I/10          B  A's phases swapped:  long -I/10, then short +I
      D  short -10 I,    then long +I             C  D's phases swapped:  long +I,    then short -10 I

At the same K, A and B therefore deliver a tenth of the charge of C and D.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numba import njit

from adapters.interface import PlantCapabilities, Pulses, SignalSpec, StepResult, StimCommand, StimLimits, StimState
from plants.parkinsons.popovych2019 import Network, NetworkParams, Numerics, Popovych2019Plant
from plants.parkinsons.popovych2019.controlled import LFP, X
from plants.parkinsons.popovych2019.model import _FM, _advance, whole

from .params import NUMERICS, SMOOTH_HOLD_STEPS, STRONG

Waveform = Literal["smooth", "A", "B", "C", "D"]


@dataclass(frozen=True)
class FeedbackPulse:
    frequency_hz: float = 130.0                   # Results, Pulsatile feedback
    pw_ms: float = 0.5                            # the short phase: 0.5 or 0.2 (Results, Pulsatile feedback)
    ratio: int = 10                               # short to long 1:10


@dataclass(frozen=True)
class FeedbackPlantConfig:
    network: NetworkParams = STRONG
    waveform: Waveform = "D"
    pulse: FeedbackPulse = field(default_factory=FeedbackPulse)
    numerics: Numerics = NUMERICS
    noise: float = 0.0                            # mu (S2 Text), on every STN and GPe cell; mV/sqrt(ms) is our reading
    amplitude_limit: float = 1000.0               # a bound of ours, wide enough for the NDF onset
    spinup_s: float = 0.0                         # noise-free, unstimulated, before t = 0


def stimulus_wave(waveform: Waveform, pulse: FeedbackPulse, num: Numerics) -> np.ndarray:
    """Istim for a unit command, one value per integration step over one plant step."""
    if waveform == "smooth":
        return np.ones(SMOOTH_HOLD_STEPS)
    if waveform not in ("A", "B", "C", "D"):
        raise ValueError(f"unknown waveform {waveform!r}")
    m = num.steps_per_ms
    period = whole(1000.0 * m / pulse.frequency_hz, "the pulse period")
    short = whole(pulse.pw_ms * m, "the pulse width")
    if short < 1 or (1 + pulse.ratio) * short > period:
        raise ValueError("the pulse doesn't fit its period")
    s, l = (1.0, -1.0 / pulse.ratio) if waveform in "AB" else (-float(pulse.ratio), 1.0)
    first, second = np.full(short, s), np.full(pulse.ratio * short, l)
    if waveform in "BC":
        first, second = second, first
    w = np.zeros(period)
    w[:first.size + second.size] = np.concatenate([first, second])
    return w


@njit(cache=True, error_model="numpy", fastmath=_FM)
def _advance_noisy(y, f, dt, waves, amp, P, thr, every, k0, lfp_out, x_out, sp_step, sp_cell, xi):
    """`_advance` with the current xi[step, cell] added to every cell, constant over each step."""
    cs, cg, ts, tg, net, off_s, off_g, iapp_s, iapp_g, eps_s, eps_g = P
    n = y.shape[1]
    a, b = iapp_s.copy(), iapp_g.copy()
    Q = (cs, cg, ts, tg, net, off_s, off_g, a, b, eps_s, eps_g)
    nsp = nout = 0
    for i in range(waves.size):
        for j in range(n):
            a[j] = iapp_s[j] + xi[i, j]
            b[j] = iapp_g[j] + xi[i, n + j]
        nsp += _advance(y, f, dt, waves[i:i + 1], amp, Q, thr, every, k0 + i, lfp_out[nout:], x_out[nout:],
                        sp_step[nsp:], sp_cell[nsp:])
        if (k0 + i + 1) % every == 0:
            nout += 1
    return nsp


class NoisyNetwork(Network):
    """dv = ... + mu dW on every cell (S2 Text): over a step the noise is the constant current
    Cm mu N(0, 1) / sqrt(dt), which gives v the variance mu^2 dt per step (our reading)."""

    def __init__(self, params: NetworkParams, numerics: Numerics, seed: int, mu: float):
        super().__init__(params, numerics, seed)
        self._rng = np.random.default_rng([seed, 2017])       # its own stream
        self._scale = np.repeat([params.stn.Cm, params.gpe.Cm], params.n) * mu / np.sqrt(numerics.dt)

    def advance(self, waves: np.ndarray, amp: float | np.ndarray = 0.0):
        n, every = self.p.n, self.num.record_every
        waves = np.ascontiguousarray(waves, dtype=float)
        amp = np.array(np.broadcast_to(np.asarray(amp, dtype=float), (n,)))
        nout = (self.k + waves.size) // every - self.k // every
        lfp, x = np.empty(nout), np.empty(nout)
        cap = int(2 * n * (2 + 2 * waves.size / self.num.steps_per_ms))
        st, ce = np.empty(cap, np.int64), np.empty(cap, np.int64)
        xi = self._rng.standard_normal((waves.size, 2 * n)) * self._scale
        m = _advance_noisy(self.y, self.f, self.num.dt, waves, amp, self._P, self.num.spike_threshold_mv,
                           every, self.k, lfp, x, st, ce, xi)
        if m > cap:
            raise RuntimeError("spike buffer overflow")
        self.k += waves.size
        if not (np.isfinite(self.y).all() and np.isfinite(self.f).all()):
            raise FloatingPointError(f"the state isn't finite at t = {self.t_ms:.3f} ms")
        return lfp, x, st[:m] / self.num.steps_per_ms, ce[:m]


class Popovych2017PulsatilePlant(Popovych2019Plant):
    """`amplitude` is the feedback signal Istim (Eq. 6 or 7) in pA/um2, positive or negative. One
    plant step is one pulse period, or one hold of the smooth signal. Resets, spin-ups and the
    recorded signals are the parent's."""

    def __init__(self, config: FeedbackPlantConfig | None = None, seed: int = 0,
                 spun_up: dict[int, tuple[np.ndarray, np.ndarray]] | None = None):
        self.config = c = config or FeedbackPlantConfig()
        self._spun_up = dict(spun_up or {})
        self.seed = seed
        self.smooth = c.waveform == "smooth"
        self._wave = stimulus_wave(c.waveform, c.pulse, c.numerics)
        self._profile = np.ones(c.network.n)          # every STN cell alike
        rate = 1000.0 * c.numerics.steps_per_ms / c.numerics.record_every
        step_s = self._wave.size / c.numerics.steps_per_ms / 1000.0
        self._caps = PlantCapabilities(
            stim=StimLimits(amplitude=(-c.amplitude_limit, c.amplitude_limit), amplitude_units="pA/um2", on_off=True),
            signals=(SignalSpec(X, "1", rate, "filtered LFP x = u' (Eq. 5)"),
                     SignalSpec(LFP, "1", rate, "raw LFP: mean synaptic variable of the STN cells")),
            min_step_s=step_s,
            # a smooth current has no pulse rate or width: both read 0
            initial_stim=StimState(0.0 if self.smooth else c.pulse.frequency_hz, 0.0,
                                   0.0 if self.smooth else c.pulse.pw_ms, False),
        )
        self.reset()

    def reset(self, seed: int | None = None):
        out = super().reset(seed)
        if self.config.noise:
            y, f = self.net.y, self.net.f
            self.net = NoisyNetwork(self.config.network, self.config.numerics, self.seed, self.config.noise)
            self.net.y[:], self.net.f[:] = y, f
        return out

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        r = super().step(duration_s, command)
        return StepResult(r.observation, Pulses.empty(), r.stim) if self.smooth else r

    def drop_spikes_before(self, t_ms: float) -> None:
        """Forget earlier spikes and join the rest: a smooth run makes 3250 pieces a second."""
        t, c = self.spikes()
        keep = t >= t_ms
        self._spikes = [(t[keep], c[keep])]
