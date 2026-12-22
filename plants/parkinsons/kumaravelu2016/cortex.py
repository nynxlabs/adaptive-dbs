"""Cortical cells: Izhikevich regular-spiking (RS) and fast-spiking interneurons (FSI).

§2.1, Appendix A: dv/dt = 0.04 v^2 + 5 v + 140 - u - Isyn + Iext,
du/dt = a (b v - u); v >= 30 mV -> v = c, u += d. No capacitance term (§2.1).
"""
from __future__ import annotations

import numpy as np


def init_state(p: dict, shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    """v at the reset value c, u = b*v (our choice; the paper gives no values)."""
    v = np.full(shape, p["c"])
    return {"v": v, "u": p["b"] * v}


def advance(st: dict[str, np.ndarray], p: dict, i_syn: np.ndarray, i_ext: np.ndarray, dt: float) -> np.ndarray:
    """One forward-Euler step in place. Returns the boolean spike array (v reached v_peak)."""
    v, u = st["v"], st["u"]
    dv = 0.04 * v * v + 5.0 * v + 140.0 - u - i_syn + i_ext
    du = p["a"] * (p["b"] * v - u)
    v = v + dt * dv
    u = u + dt * du
    spikes = v >= p["v_peak"]
    st["v"] = np.where(spikes, p["c"], v)
    st["u"] = np.where(spikes, u + p["d"], u)
    return spikes
