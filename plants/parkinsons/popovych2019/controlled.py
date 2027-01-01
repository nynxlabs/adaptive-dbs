"""The network behind the shared `Plant` interface (`adapters.interface`).

One plant step is one pulse period (1000/130 ms): Eq. (7) reads the amplification factor A(t_n)
once, at the pulse onset, so a command takes effect at the next pulse and a pulse in flight always
finishes (our choice). Longer steps deliver several pulses of the same amplitude.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from adapters.interface import (
    Observation, PlantCapabilities, Pulses, SignalSpec, StepResult, StimCommand, StimCommandError, StimLimits,
    StimState, whole_steps,
)

from .model import Network, pulse_wave, whole
from .params import NetworkParams, Numerics, PulseShape

X = "stn_lfp_filtered"
LFP = "stn_lfp"


@dataclass(frozen=True)
class PlantConfig:
    network: NetworkParams = field(default_factory=NetworkParams)
    pulse: PulseShape = field(default_factory=PulseShape)
    numerics: Numerics = field(default_factory=Numerics)
    # The range commands are checked against. A bound of ours, not the paper's: Fig. S4 states
    # feedback gains up to K = 100, with a signal S of the order of the LFP.
    amplitude_limit: float = 100.0
    # Relative strength of the stimulus at each STN cell. The paper stimulates every cell alike.
    stim_profile: tuple[float, ...] | None = None
    # Unstimulated time simulated by every reset, before t = 0. The paper stimulates a
    # synchronized network; from our fresh start that takes some 40-60 s, or the cells settle into
    # a wave round the ring (README.md).
    spinup_s: float = 0.0


def spin_up(config: PlantConfig, seed: int, spikes: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The state (y, f) of network `seed` after `config.spinup_s` without stimulation. `spikes`, if
    given, gets one (times in ms from the fresh start, cells) pair per simulated second."""
    net = Network(config.network, config.numerics, seed)
    left = whole(config.spinup_s * 1000.0 * config.numerics.steps_per_ms, "the spin-up")
    while left:                      # in one-second pieces: the spike buffers grow with the piece
        n = min(left, 1000 * config.numerics.steps_per_ms)
        _, _, t, c = net.advance(np.zeros(n))
        if spikes is not None:
            spikes.append((t, c))
        left -= n
    return net.y, net.f


class Popovych2019Plant:
    """`amplitude` is the paper's A(t_n): the size of the recharge phase in pA/um2 (the cathodic
    phase is `pulse.ratio` times larger, with the opposite sign). It may be negative, because the
    feedback signal S(t) oscillates around zero: the pulse then flips."""

    def __init__(self, config: PlantConfig | None = None, seed: int = 0,
                 spun_up: dict[int, tuple[np.ndarray, np.ndarray]] | None = None):
        """`spun_up`: network states after the spin-up, by seed, if they were computed before
        (`spin_up`); a seed that isn't there is computed on its first reset and kept."""
        self.config = c = config or PlantConfig()
        self._spun_up = dict(spun_up or {})
        self.seed = seed
        self._wave = pulse_wave(c.pulse, c.numerics)
        rate = 1000.0 * c.numerics.steps_per_ms / c.numerics.record_every
        off = StimState(frequency_hz=c.pulse.frequency_hz, amplitude=0.0, pulse_width_ms=c.pulse.pw_ms, on=False)
        self._caps = PlantCapabilities(
            stim=StimLimits(amplitude=(-c.amplitude_limit, c.amplitude_limit), amplitude_units="pA/um2", on_off=True),
            signals=(SignalSpec(X, "1", rate, "filtered LFP x = u' (Eq. 6)"),
                     SignalSpec(LFP, "1", rate, "raw LFP: mean synaptic variable of the STN cells")),
            min_step_s=1.0 / c.pulse.frequency_hz,
            initial_stim=off,
        )
        if c.stim_profile is not None and len(c.stim_profile) != c.network.n:
            raise ValueError("stim_profile needs one value per STN cell")
        self._profile = np.ones(c.network.n) if c.stim_profile is None else np.asarray(c.stim_profile, dtype=float)
        self.reset()

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def _observe(self, t0_s: float, x: np.ndarray, lfp: np.ndarray) -> Observation:
        return Observation(t0_s, self.net.t_ms / 1000.0, {X: x, LFP: lfp}, {s.name: s for s in self._caps.signals})

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        self.net = Network(self.config.network, self.config.numerics, self.seed)
        if self.config.spinup_s:
            if self.seed not in self._spun_up:
                self._spun_up[self.seed] = spin_up(self.config, self.seed)
            y, f = self._spun_up[self.seed]
            self.net.y[:], self.net.f[:] = y, f
        self.stim = self._caps.initial_stim
        self._spikes: list[tuple[np.ndarray, np.ndarray]] = []
        return self._observe(0.0, np.zeros(0), np.zeros(0))

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        problems = self._caps.stim.problems(command)
        if problems:
            raise StimCommandError("; ".join(problems))
        periods = whole_steps(duration_s, self._caps.min_step_s)
        if periods is None:
            raise ValueError(f"{duration_s} s isn't a whole number of pulse periods ({self._caps.min_step_s} s)")
        self.stim = self.stim.apply(command)
        a = self.stim.amplitude if self.stim.on else 0.0
        t0 = self.net.t_ms / 1000.0
        lfp, x, st, sc = self.net.advance(np.tile(self._wave, periods), a * self._profile)
        self._spikes.append((st, sc))
        if a:
            onsets = t0 + np.arange(periods) * self._caps.min_step_s
            pulses = Pulses(onsets, np.full(periods, a), np.full(periods, self.config.pulse.pw_ms))
        else:
            pulses = Pulses.empty()
        return StepResult(self._observe(t0, x, lfp), pulses, self.stim)

    def spikes(self) -> tuple[np.ndarray, np.ndarray]:
        """(times in ms, cells) since the reset; STN cells are 0..n-1, GPe cells n..2n-1."""
        if not self._spikes:
            return np.zeros(0), np.zeros(0, np.int64)
        return tuple(np.concatenate(a) for a in zip(*self._spikes))
