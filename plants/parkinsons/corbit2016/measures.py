"""Spike measures of Corbit et al. (2016), Methods, Model analysis. They work on any circuit that records single cells.

Each takes one array of spike times per cell, in ms.
"""
from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

from .params import SYNC_BIN_MS, SYNC_OTHERS, SYNC_WINDOW_MS


def spike_synchrony(spikes: Sequence[np.ndarray], start_ms: float, stop_ms: float) -> float:
    """chi: the variance over time of the group's mean spike count, over the mean of the cells' own variances.

    Counts are in 15 ms bins, and a last partial bin is dropped. There is no square root. 1 means all cells fire together,
    about 1/N that N cells are independent. nan if no cell's count varies.
    """
    n_bins = int((stop_ms - start_ms) // SYNC_BIN_MS)
    if n_bins < 2:
        raise ValueError("need at least two 15 ms bins")
    edges = start_ms + SYNC_BIN_MS * np.arange(n_bins + 1)
    # np.histogram closes its last bin; ours are all half-open, so spikes on the final edge are left out
    counts = np.array([np.histogram(np.asarray(s)[np.asarray(s) < edges[-1]], edges)[0] for s in spikes], float)
    own = counts.var(axis=1).mean()
    return float(counts.mean(axis=0).var() / own) if own > 0 else float("nan")


def synchronous_spikes(spikes: Sequence[np.ndarray], *, count: Literal["spikes", "cells"]) -> list[np.ndarray]:
    """For each cell, which of its spikes are synchronous: at least three others within 10 ms on either side.

    `count` says three of what, and has no default: "spikes" counts every other spike of the group, the
    cell's own included, and "cells" counts the other cells that spiked.
    """
    if count not in ("spikes", "cells"):
        raise ValueError(f"count must be 'spikes' or 'cells', not {count!r}")
    window = SYNC_WINDOW_MS + 1e-6  # so that rounding doesn't drop a spike exactly 10 ms away
    trains = [np.sort(np.asarray(s, float)) for s in spikes]
    flags = []
    for i, train in enumerate(trains):
        near = np.array([np.searchsorted(other, train + window, "right")
                         - np.searchsorted(other, train - window, "left") for other in trains])
        if count == "spikes":
            others = near.sum(axis=0) - 1  # not the spike itself
        else:
            others = (np.delete(near, i, axis=0) > 0).sum(axis=0)
        flags.append(others >= SYNC_OTHERS)
    return flags
