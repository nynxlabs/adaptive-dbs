"""The paper's proportional laws as a JAX control hook, for the parity runs and the tests.

FieldProportional (controllers/parkinsons/detorakis2015/field_proportional.py) stays the controller;
this is the same law written for STNGPeFieldJax.run(control=...), checked against it in
test_jax.py."""
from __future__ import annotations

from typing import Any


def proportional(kc, lanes: int, n: int = 10, mode: str = "spatial", delay_steps: int = 0, dr: float = 1.0 / 60,
                 on_step: int = 0, dtype: str = "float64") -> tuple[Any, Any]:
    """(control, its first state). Eq. 2, 6: u = -k_c z1(t - T) per node ("spatial"); Eq. 5: u =
    -k_c dr sum z1 ("single"). Observed every step, applied from step ``on_step``; the delayed
    measurement is zero until T steps have been measured. kc: a scalar or (lanes, 1)."""
    import jax.numpy as jnp
    import numpy as np

    L = delay_steps + 1

    def control(buf, z1, z2, k):
        buf = buf.at[k % L].set(z1)
        e = buf[(k - delay_steps) % L]   # zeros until written: the buffer starts empty
        u = -kc * e if mode == "spatial" else -kc * dr * e.sum(-1, keepdims=True)
        return buf, jnp.where(k >= on_step, u, 0.0)

    return control, np.zeros((L, lanes, n), dtype)
