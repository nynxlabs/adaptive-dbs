"""Electrodes beside the STN array (Methods, Stimulation Setup; Fig. 2).

An electrode at cell j records X_j = -i_j - w1 (i_{j-1} + i_{j+1}) - w2 (i_{j-2} + i_{j+2}) + I_stim,j, with
i the cells' synaptic currents, and what it injects reaches cells j, j+-1 and j+-2 with weights 1, w1 and
w2. Two choices of ours: the array is a ring here too, and the spread is applied once, to each electrode's own
output. We made both with the captions of Figs. 5 and 6 in hand, and they give the shares printed there.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .model import N

# Electrode positions, numbered from 1 as in the captions of Figs. 5-8
SITES = {"one": (5,), "two_adjacent": (5, 6), "two_apart": (5, 7), "three_adjacent": (5, 6, 7), "three_apart": (5, 7, 9)}


@dataclass(frozen=True)
class Electrodes:
    sites: tuple[int, ...]  # cells, from 1 to 10
    w1: float
    w2: float

    def __post_init__(self) -> None:
        if not self.sites or not all(1 <= s <= N for s in self.sites) or len(set(self.sites)) != len(self.sites):
            raise ValueError(f"electrode sites are different cells from 1 to {N}, not {self.sites}")

    @property
    def kernel(self) -> np.ndarray:
        """(N, N), symmetric: 1 on the diagonal, w1 and w2 at ring distance 1 and 2."""
        d = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
        d = np.minimum(d, N - d)
        return np.where(d == 0, 1.0, np.where(d == 1, self.w1, np.where(d == 2, self.w2, 0.0)))

    @property
    def mask(self) -> np.ndarray:
        """(N,): 1 at the cells with an electrode."""
        m = np.zeros(N)
        m[[s - 1 for s in self.sites]] = 1.0
        return m

    @property
    def stimulated_fraction(self) -> float:
        return float(np.mean(self.kernel @ self.mask > 0))


class ElectrodeArray:
    """One `Electrodes` per lane."""

    def __init__(self, lanes: Sequence[Electrodes]):
        self._k = np.stack([e.kernel for e in lanes])
        self._m = np.stack([e.mask for e in lanes])

    def spread(self, current: np.ndarray) -> np.ndarray:
        """I_stim at every cell from the electrodes' own currents, both (lanes, N)."""
        return np.einsum("lij,lj->li", self._k, self._m * current)

    def lfp(self, i_syn: np.ndarray, I_stim: np.ndarray | float = 0.0) -> np.ndarray:
        """X_j at every cell, (lanes, N). Only the entries at electrode sites are recorded by an electrode."""
        return -np.einsum("lij,lj->li", self._k, i_syn) + I_stim
