"""Targets, plant-identification input and scores of Su et al. 2019 and Zhu et al. 2021.

Su et al. (Front Neurosci 13:956) turn stimulation on at 2 s of a 30 s run and score the mean
frequency and beta power from 2 to 30 s, the response time, and for moving targets the correlation
between target and beta power from 3.5 to 30 s. Zhu et al. (15:750806) score the root mean square
error over the last 4 s. Both CC BY 4.0; written from the papers only.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from adapters.interface import Plant, StimCommand

START_S, END_S = 2.0, 30.0
CORRELATION_FROM_S = 3.5
STEP_RANGE = (110.0, 220.0)              # targets drawn uniformly
STEP_HOLDS_S = (10.0, 5.0, 2.0, 1.0, 0.5)
SINE_RANGE = (90.0, 200.0)
SINE_HZ = (0.05, 0.3, 0.5, 1.0)
EXCITATION_HZ, EXCITATION_HOLD_S, EXCITATION_N = (5.0, 200.0), 0.4, 1000
BETA_BIN_S = 0.1
TARGET_STREAM, EXCITATION_STREAM = 1, 2   # keep these draws apart from the plant's, which has the same seed


class StepTargets:
    """A target that jumps to a new uniform random value every `hold_s`, from t = 0."""

    def __init__(self, hold_s: float, seed: int, end_s: float = END_S):
        self.hold_s = hold_s
        self.levels = np.random.default_rng((seed, TARGET_STREAM)).uniform(*STEP_RANGE, math.ceil(end_s / hold_s) + 1)

    def __call__(self, t_s: float) -> float:
        return float(self.levels[min(int(t_s / self.hold_s + 1e-9), len(self.levels) - 1)])


class SineTarget:
    """A sine between 90 and 200. We didn't find its phase: ours starts at the middle, rising."""

    def __init__(self, frequency_hz: float):
        self.f = frequency_hz

    def __call__(self, t_s: float) -> float:
        lo, hi = SINE_RANGE
        return (lo + hi) / 2 + (hi - lo) / 2 * math.sin(2 * math.pi * self.f * t_s)


def window_mean(t, x, lo: float = START_S, hi: float = END_S) -> float:
    t, x = np.asarray(t), np.asarray(x)
    return float(np.mean(x[(t > lo + 1e-9) & (t <= hi + 1e-9)]))


def response_time(t, beta, target: float, start_s: float = START_S) -> float:
    """Time from stimulation onset until beta power first reaches the target (NaN if never)."""
    t, beta = np.asarray(t), np.asarray(beta)
    hit = np.flatnonzero((t > start_s + 1e-9) & (beta <= target))
    return float(t[hit[0]] - start_s) if len(hit) else math.nan


def tracking_correlation(t, beta, target, lo: float = CORRELATION_FROM_S, hi: float = END_S) -> float:
    """Pearson correlation between beta power and the target function over [lo, hi] s."""
    t, beta = np.asarray(t), np.asarray(beta)
    keep = (t >= lo - 1e-9) & (t <= hi + 1e-9)
    return float(np.corrcoef(beta[keep], [target(s) for s in t[keep]])[0, 1])


def rmse_last(t, beta, target: float, last_s: float = 4.0) -> float:
    """Zhu et al. Eq. (20) over the last 4 s."""
    t, beta = np.asarray(t), np.asarray(beta)
    keep = t > t[-1] - last_s + 1e-9
    return float(np.sqrt(np.mean((beta[keep] - target) ** 2)))


def excite(plant: Plant, signal: str, seed: int, n: int = EXCITATION_N,
           pulse: StimCommand = StimCommand()) -> tuple[np.ndarray, np.ndarray]:
    """Su et al.'s identification data: `n` uniform random frequencies, 0.4 s each.

    Returns (u, y): the frequencies, and for each the mean of its four 0.1 s beta values (the
    signal's value at the end of each 0.1 s; `signal` must cover the 0.1 s before each sample).
    `pulse` can set the amplitude and width.
    """
    u = np.random.default_rng((seed, EXCITATION_STREAM)).uniform(*EXCITATION_HZ, n)
    plant.reset(seed)
    y = []
    for f in u:
        cmd = replace(pulse, frequency_hz=float(f), on=True)
        bins = []
        for _ in range(round(EXCITATION_HOLD_S / BETA_BIN_S)):
            bins.append(plant.step(BETA_BIN_S, cmd).observation.latest(signal))
            cmd = StimCommand()
        y.append(np.mean(bins))
    return u, np.array(y)
