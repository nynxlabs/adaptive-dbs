"""Parts of the network of Girard et al. (2021): connection counts, dendritic attenuation, the neuron, the
selection test's input rates and the selection measures. Anything we didn't find in the paper is a required
argument. There is no network here yet: README.md lists what it would still need.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import (
    CELLS_PER_CHANNEL, DENDRITE_DIAMETER, DENDRITE_LENGTH, FOCUSED, MAX_HZ, PROJECTING, R_I_OHM_CM, R_M_OHM_CM2,
    REDUNDANCY, REFRACTORY, REST_HZ, TAU_M,
)


# ------------------------------------------------------------------ connections
def synapses_per_target(source: str, target: str, boutons: float, input_pool: float | None = None) -> float:
    """Eq. 4: input synapses one `target` cell gets from `source`, given the boutons of one source cell.

    `input_pool` is the number of source cells per channel, needed for CSN, PTN and CMPf (12,000 in
    Table 2's note; we didn't find whether that's per channel or in total).
    """
    if source in CELLS_PER_CHANNEL:
        if input_pool is not None:
            raise ValueError(f"{source} has its size in Table 1, input_pool is for the outside inputs")
        n_source = CELLS_PER_CHANNEL[source]
    elif input_pool is None:
        raise ValueError(f"give input_pool, the {source} cells per channel")
    else:
        n_source = input_pool
    return PROJECTING[source, target] * n_source * boutons / CELLS_PER_CHANNEL[target]


def draw_sources(rng: np.random.Generator, source: str, target: str, synapses: float, channel: int, channels: int,
                 pool: int, repeats: bool, redundancy: float = REDUNDANCY) -> np.ndarray:
    """Source cells of one target cell in `channel` (section 2.1), numbered channel by channel.

    synapses / redundancy cells, the fraction being the chance of one more; from the same channel if the
    projection is focused, from all if diffuse. `pool` is the number of source cells per channel and
    `repeats` says whether a source may be drawn twice. The target cell itself isn't left out.
    """
    if not 0 <= channel < channels:
        raise ValueError(f"channel {channel} of {channels}")
    mean = synapses / redundancy
    count = int(mean) + int(rng.random() < mean - int(mean))
    first, size = (channel * pool, pool) if FOCUSED[source, target] else (0, channels * pool)
    if count > size and not repeats:
        raise ValueError(f"{source} to {target} needs {count} sources from a pool of {size}: allow repeats")
    return first + rng.choice(size, count, replace=repeats)


def attenuation(target: str, location: float | np.ndarray) -> float | np.ndarray:
    """Eqs. 5 and 6: how much of a synapse's potential reaches the soma; `location` runs from 0 to 1."""
    length_cm, diameter_cm = DENDRITE_LENGTH[target] * 1e-4, DENDRITE_DIAMETER[target] * 1e-4
    electrotonic = length_cm * np.sqrt(4.0 * R_I_OHM_CM / (diameter_cm * R_M_OHM_CM2))
    return np.cosh(electrotonic * (1.0 - location)) / np.cosh(electrotonic)


# ------------------------------------------------------------------ the neuron
@dataclass
class Neurons:
    """Leaky integrate-and-fire cells of one nucleus, Eq. 2 with rest at 0 mV.

    `threshold` (mV) is the caller's; `THRESHOLD_RANGE` has the range over the fifteen versions.
    After a spike V is 0 and stays there for the refractory period (our reading of "refractory period").
    """
    nucleus: str
    count: int
    threshold: float
    dt: float                                   # ms

    def __post_init__(self) -> None:
        self._decay = np.exp(-self.dt / TAU_M[self.nucleus])
        self._hold = round(REFRACTORY / self.dt)
        if self._hold < 1 or abs(self._hold * self.dt - REFRACTORY) > 1e-9:
            raise ValueError(f"dt must divide the {REFRACTORY} ms refractory period")
        self.v = np.zeros(self.count)
        self._left = np.zeros(self.count, int)

    def step(self, v_in: float | np.ndarray) -> np.ndarray:
        """Advance by dt with the input potential held at `v_in` (mV); returns which cells fired."""
        free = self._left == 0
        self.v = np.where(free, v_in + (self.v - v_in) * self._decay, 0.0)
        self._left[~free] -= 1
        fired = free & (self.v >= self.threshold)
        self.v[fired] = 0.0
        self._left[fired] = self._hold
        return fired


def steady_rate(nucleus: str, threshold: float, v_in: float) -> float:
    """Firing rate (Hz) of Eq. 2 under a constant input potential, with the refractory period."""
    if v_in <= threshold:
        return 0.0
    return 1000.0 / (REFRACTORY + TAU_M[nucleus] * np.log(v_in / (v_in - threshold)))


# ------------------------------------------------------------------ selection test (section 3.3)
def input_rate(source: str, salience: float) -> float:
    """Rate (Hz) of the raised CSN or PTN cells of a channel: linear from rest at 0 to the maximum at 1."""
    if source not in ("CSN", "PTN"):
        raise ValueError("salience drives CSN and PTN only; CM/Pf is held constant")
    if not 0.0 <= salience <= 1.0:
        raise ValueError("salience runs from 0 to 1")
    return REST_HZ[source] + salience * (MAX_HZ[source] - REST_HZ[source])


def channel_efficiency(gpi_hz: np.ndarray, rest_hz: float) -> np.ndarray:
    """Eq. 9, for GPi rates whose last axis is the channel."""
    if rest_hz <= 0:
        raise ValueError("the resting GPi rate must be positive")
    return np.maximum(0.0, 1.0 - np.asarray(gpi_hz, float) / rest_hz)


def selection(efficiency: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eqs. 10 and 11: efficiency of the winner, and distortion (NaN when no channel is selected).

    Every channel on the last axis counts, so leave out one that isn't competing.
    """
    e = np.asarray(efficiency, float)
    best, total = e.max(axis=-1), e.sum(axis=-1)
    distortion = np.full(best.shape, np.nan)
    np.divide(total - best, total, out=distortion, where=total > 0)
    return best, distortion


def winner(efficiency: np.ndarray, margin: float) -> np.ndarray:
    """Index of the winning channel of two, or -1 for a draw (difference under `margin`).

    Section 3.3 uses 0.05. The caller passes it in.
    """
    e = np.asarray(efficiency, float)
    if e.shape[-1] != 2:
        raise ValueError("the test compares two channels")
    return np.where(np.abs(e[..., 0] - e[..., 1]) < margin, -1, e.argmax(axis=-1))


def totals(best: np.ndarray, distortion: np.ndarray) -> tuple[float, float]:
    """Summed efficiency and distortion over all salience pairs; an undefined distortion adds nothing."""
    return float(np.sum(best)), float(np.nansum(distortion))
