"""simulate(): run N ms and return what experiments and controllers usually need."""
from __future__ import annotations

from typing import Any

import numpy as np

from .analysis import rates, spike_counts
from .network import build
from .params import N_CELLS, POPULATIONS


def simulate(config: dict[str, Any] | None, seed: int, duration_ms: float, stim: dict | None = None,
             transient_ms: float = 500.0, bin_ms: float = 1.0) -> dict[str, Any]:
    """Build a plant, run transient_ms + duration_ms, and keep the last duration_ms
    (the transient is our choice; the paper gives no value).

    Returns:
      "spike_times": {pop: [[times of cell c of network b] for c] for b}, ms from the plant start
      "rates": {pop: (n_networks, 10)} spikes/s
      "signal": {"gpi": ..., "stn": ...} population spike counts per bin, (n_networks, n_bins)
      "signal_fs_hz", "t0_ms", "t1_ms", "plant"
    """
    plant = build(config, seed)
    b = plant.B
    out = plant.step(transient_ms + duration_ms, stim)
    t0, t1 = out["t_start_ms"] + transient_ms, out["t_end_ms"]
    res: dict[str, Any] = {"t0_ms": t0, "t1_ms": t1, "signal_fs_hz": 1000.0 / bin_ms, "plant": plant,
                           "spike_times": {}, "rates": {}, "signal": {}, "spikes": out["spikes"]}
    for p in POPULATIONS:
        sp = out["spikes"][p]
        keep = sp["t"] >= t0
        res["spike_times"][p] = [[np.sort(sp["t"][keep & (sp["net"] == i) & (sp["cell"] == c)]) for c in range(N_CELLS)]
                                 for i in range(b)]
        res["rates"][p] = rates(sp, b, t0, t1)
    for p in ("gpi", "stn"):
        res["signal"][p] = spike_counts(out["spikes"][p], b, t0, t1, bin_ms).sum(axis=1)
    return res
