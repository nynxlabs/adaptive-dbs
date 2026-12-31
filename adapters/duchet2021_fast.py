"""Compiled loop for the stimulation runs of Duchet et al. 2021: 5000 s at 1 ms is five million steps, thousands of times.

The same model, tracker and rules as `DuchetPlant` with `PhaseSpaceStim` or `PhaseLockedPulse`, in one numba function.
`tests/test_duchet2021_fast.py` checks that both give the same pulses at the same steps and the same signal.

A run starts at the fixed point and has a lead-in without stimulation (Duchet et al. 2020, appendix 7): a ramp-up,
then a stretch that gives the tracker its centre and threshold, then tracking alone until the trial starts. Only
the trial counts for the power.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from plants.essential_tremor.duchet2021 import WCParams

NONE, PHASE_SPACE, PHASE_LOCKED = 0, 1, 2


@dataclass(frozen=True)
class LeadIn:
    """Steps: `ramp`, then `stats` for the tracker's mean and SD, and the trial starts at step `start`."""

    ramp: int
    stats: int
    start: int

    def __post_init__(self) -> None:
        if not (self.ramp >= 0 and self.stats > 1 and self.start >= self.ramp + self.stats):
            raise ValueError("the trial can't start before the tracker has its mean and SD")

    @classmethod
    def from_periods(cls, period_s: float, dt_s: float, ramp: float, stats: float, start: float) -> LeadIn:
        return cls(*(round(n * period_s / dt_s) for n in (ramp, stats, start)))


@dataclass(frozen=True)
class RunResult:
    power: float       # variance of E over the trial: the integral of its PSD, mean removed
    pulses: int        # in the trial
    centre: float      # the tracker's centre
    threshold: float   # and threshold, activity


def _constants(p: WCParams) -> tuple[float, ...]:
    return (p.w_EE, p.w_IE, p.w_EI, p.eta_E, p.eta_I, p.nu_s, p.beta, p.zeta)


@njit(cache=True, nogil=True)
def _advance(c, E, I, dt, rng):
    w_EE, w_IE, w_EI, eta_E, eta_I, nu, beta, zeta = c
    dE = (-E + 1.0 / (1.0 + math.exp(-beta * (eta_E + w_EE * E - w_IE * I - 1.0)))) / nu
    dI = (-I + 1.0 / (1.0 + math.exp(-beta * (eta_I + w_EI * E - 1.0)))) / nu
    s = zeta * math.sqrt(dt)
    nE = rng.standard_normal()
    nI = rng.standard_normal()
    return E + dt * dE + s * nE, I + dt * dI + s * nI


@njit(cache=True, nogil=True)
def _trajectory(c, E, I, dt, steps, rng):
    out = np.empty((steps + 1, 2))
    out[0, 0], out[0, 1] = E, I
    for k in range(steps):
        E, I = _advance(c, E, I, dt, rng)
        out[k + 1, 0], out[k + 1, 1] = E, I
    return out


def trajectory(p: WCParams, start, steps: int, dt_s: float, rng: np.random.Generator) -> np.ndarray:
    """(steps + 1, 2): what `simulate` gives for one start and the same generator, compiled."""
    return _trajectory(_constants(p), float(start[0]), float(start[1]), dt_s, steps, rng)


@njit(cache=True, nogil=True)
def _bin(v, lo, h, n):
    return min(max(int(round((v - lo) / h)), 0), n - 1)


@njit(cache=True, nogil=True)
def _best_now(ahead, since2, period2, stride, b):
    """Algorithm 2's comparison. Times are in half steps since the crossing; `ahead` has one entry every `stride` steps."""
    if since2 >= period2:
        return True
    now = ahead[0]
    end = float(period2) ** -b
    span = float(since2) ** -b - end
    last = min((period2 - since2) // (2 * stride), len(ahead) - 1)
    for k in range(1, last + 1):
        g = ahead[k]
        if g < 0.0 and ((float(since2 + 2 * stride * k) ** -b - end) / span) * g <= now:
            return False
    return True


@njit(cache=True, nogil=True)
def _run(c, E, I, dt, ramp, stats, start, steps, rng, mode, amplitude, threshold_sd,
         gamma, lo_E, h_E, lo_I, h_I, stride, b, rest, phase, in_update, signal, kicks):
    s1 = s2 = 0.0
    centre, T = 0.0, 0.0
    m = v = 0.0                 # of the trial, about the tracker's centre
    below = -1                  # step at which E was last below the band, -1 if it has been above since
    crossing2 = period2 = -1    # last crossing and previous period, in half steps
    done, last_pulse, pulses = False, -(1 << 40), 0
    fraction = phase / (2.0 * math.pi) - 1e-9 / (2.0 * math.pi)
    record = len(signal) > 0
    for i in range(start + steps):
        if ramp <= i < ramp + stats:
            d = E - 0.5
            s1 += d
            s2 += d * d
            if i == ramp + stats - 1:
                centre = 0.5 + s1 / stats
                T = threshold_sd * math.sqrt(max(s2 / stats - (s1 / stats) ** 2, 0.0))
        on, kick = i >= start, 0.0
        if on:
            m += E - centre
            v += (E - centre) ** 2
            if record:
                signal[i - start] = E
        if mode != 0 and i >= ramp + stats:
            x, crossed, tracked = E - centre, False, period2 > 0
            if x < -T:
                below = i
            elif x > T:
                if below >= 0:
                    chi2 = below + i
                    if crossing2 >= 0:
                        period2 = chi2 - crossing2
                    crossing2, crossed = chi2, True
                below = -1
            pulse = False
            if on:
                if mode == 1:
                    if crossed:
                        done = False
                    if not done and period2 > 0 and i - last_pulse >= rest:
                        ahead = gamma[_bin(E, lo_E, h_E, gamma.shape[0]), _bin(I, lo_I, h_I, gamma.shape[1])]
                        if ahead[0] < 0.0 and _best_now(ahead, 2 * i - crossing2, period2, stride, b):
                            pulse = done = True
                else:
                    missed = crossed and tracked and not done
                    if crossed:
                        done = False
                    if missed:
                        pulse = True
                    elif not done and period2 > 0 and (2 * i - crossing2) >= fraction * period2:
                        pulse = done = True
            if pulse:
                kick, last_pulse = amplitude, i
                if record:
                    kicks[i - start] = True
                pulses += 1
        if not in_update:
            E += kick
        E, I = _advance(c, E, I, dt, rng)
        if in_update:
            E += kick
    return v / steps - (m / steps) ** 2, pulses, centre, T


_EMPTY = np.zeros((1, 1, 1), np.float32)


def run(p: WCParams, start, dt_s: float, lead_in: LeadIn, steps: int, rng: np.random.Generator, *, threshold_sd: float,
        amplitude: float = 0.0, field: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None, b: float = 0.0,
        max_stim_hz: float = 10.0, stride: int = 1, phase_rad: float | None = None, pulse_in_update: bool = True,
        signal: np.ndarray | None = None, kicks: np.ndarray | None = None) -> RunResult:
    """One trial of `steps` steps after the lead-in.

    `field` = (gamma, first, second) runs Algorithm 2 with discounting `b` (b != 0); `phase_rad` runs phase-locked pulses;
    neither: no stimulation. `gamma` holds one value every `stride` steps. `signal` (float) and `kicks` (bool), if given, are
    filled with E and the pulses at every step of the trial.
    """
    if field is not None and phase_rad is not None:
        raise ValueError("either a field or a phase")
    if (signal is None) != (kicks is None) or (signal is not None and not len(signal) == len(kicks) == steps):
        raise ValueError("give both records, one entry per step")
    if field is not None and b == 0:
        raise ValueError("b = 0 needs the limit of Eq. 5, which the compiled loop leaves out")
    gamma, first, second = field if field is not None else (_EMPTY, np.arange(2.0), np.arange(2.0))
    mode = PHASE_SPACE if field is not None else NONE if phase_rad is None else PHASE_LOCKED
    out = _run(_constants(p), float(start[0]), float(start[1]), dt_s, lead_in.ramp, lead_in.stats, lead_in.start, steps, rng,
               mode, amplitude, threshold_sd, gamma, float(first[0]), float(first[1] - first[0]), float(second[0]),
               float(second[1] - second[0]), stride, float(b), round(1.0 / (max_stim_hz * dt_s)),
               0.0 if phase_rad is None else float(phase_rad) % (2.0 * math.pi), pulse_in_update,
               np.empty(0) if signal is None else signal, np.empty(0, bool) if kicks is None else kicks)
    return RunResult(float(out[0]), int(out[1]), float(out[2]), float(out[3]))
