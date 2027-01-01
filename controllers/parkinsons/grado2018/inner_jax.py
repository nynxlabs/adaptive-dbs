"""The inner loop (inner.py) as pure JAX functions over a state dict, for a compiled closed loop.

The same alpha-SWIFT, power, phase, trigger rule and pulse as AlphaSwift and PhasePowerStimulator, whose
constants it reuses; the paper facts and our choices are cited there. The caller sets JAX up first
(plants.jax_setup, for float64) and joins these to a plant (adapters/grado2018_jax.py).

One difference in form: the reference takes its running mean from the first sample it sees and can't
fire on it. Here ``init`` gets that first sample, and a previous phase of nan means "none yet".
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .inner import AlphaSwift


def init(lfp0: np.ndarray, freq_hz: float, fs: float, mv_per_ma: float, **swift_kw) -> dict:
    """State for the lanes of ``lfp0`` (the signal at the first update), in its precision, with
    stimulation off. swift_kw: tau_slow_s, tau_fast_ratio, dc_tau_s."""
    x = np.asarray(lfp0)
    r, z = x.dtype.type, np.result_type(x.dtype, np.complex64).type
    s, n = AlphaSwift(1, freq_hz, fs, **swift_kw), x.shape[0]
    c = {"r_s": z(s.r_s), "r_f": z(s.r_f), "gain": r(s.gain), "k_dc": r(s.k_dc), "mv_per_ma": r(mv_per_ma)}
    state = {"c": c, "xs": np.zeros(n, z), "xf": np.zeros(n, z), "mean": x.copy(), "prev": np.full(n, np.nan, x.dtype),
             "pulses": np.zeros(n, np.int64), "acc": np.zeros(n, np.float64)}
    return set_parameters(state, 0.0, np.inf, 0.0)


def set_parameters(state: dict, phase, threshold_db, amplitude_ma) -> dict:
    """The state with new stimulator parameters (rad, dB, mA; scalars or one per lane), its power sum
    ``acc`` back at 0 and everything else carried on."""
    n, dtype = state["mean"].shape[0], state["mean"].dtype
    new = {k: np.broadcast_to(np.asarray(v, dtype), (n,))
           for k, v in (("phase", phase), ("threshold_db", threshold_db), ("amplitude_ma", amplitude_ma))}
    return {**state, **new, "acc": np.zeros(n, np.float64)}


def _wrap(x):
    return jnp.mod(x + jnp.pi, 2 * jnp.pi) - jnp.pi


def swift(state: dict, lfp) -> tuple[dict, jnp.ndarray, jnp.ndarray]:
    """AlphaSwift.update(): (state, power, phase). ``acc`` sums the power, in float64 at either precision."""
    c = state["c"]
    mean = state["mean"] + c["k_dc"] * (lfp - state["mean"])
    xd = lfp - mean
    xs = c["r_s"] * state["xs"] + xd
    xf = c["r_f"] * state["xf"] + xd
    X = (xs - xf) / c["gain"]
    p = X.real ** 2 + X.imag ** 2
    return {**state, "mean": mean, "xs": xs, "xf": xf, "acc": state["acc"] + p}, p, jnp.angle(X)


def phase_power_step(state: dict, lfp) -> tuple[dict, jnp.ndarray]:
    """PhasePowerStimulator.step(): (state, dv in mV per lane)."""
    prev = state["prev"]
    state, p, ph = swift(state, lfp)
    pdb = 10.0 * jnp.log10(jnp.maximum(p, 1e-30))
    d0, d1 = _wrap(prev - state["phase"]), _wrap(ph - state["phase"])
    fire = (d0 < 0) & (d1 >= 0) & ((d1 - d0) < jnp.pi) & (pdb > state["threshold_db"])   # nan prev: False
    dv = jnp.where(fire, state["amplitude_ma"] * state["c"]["mv_per_ma"], 0.0)
    return {**state, "prev": ph, "pulses": state["pulses"] + fire}, dv
