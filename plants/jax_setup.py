"""JAX settings shared by the small circuits' optional JAX backends (Holgado 2010, Detorakis 2015,
van Albada 2009). Import this before jax.

The same settings plants/parkinsons/kumaravelu2016/jaxnet.py makes for itself, so a process that
uses several backends gets one consistent setup whichever is imported first:

- no GPU memory preallocation (other jobs share the GPU), unless already set;
- XLA's CPU backend capped at AVX, unless already set: with FMA it rounds a*b + c once instead of
  twice, and the CPU path then differs from NumPy in the last bit more often than it has to
  (kumaravelu2016/PARITY.md (a)). Read only by the CPU backend, when jax first starts;
- ``jax_enable_x64``, needed for float64.

Importing a plant package never imports this module: only its JAX backend does.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "--xla_cpu_max_isa" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_cpu_max_isa=AVX").strip()

import jax  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

# control(state, z1, z2, k) -> (state, u): a pure JAX function called before step k with the
# current state (see each backend's run()).
Control = Callable[[Any, Any, Any, Any], tuple[Any, Any]]


def device_for(platform: str | None):
    """The first device of ``platform`` ("cpu" | "gpu"), or JAX's default device for None."""
    return jax.devices(platform)[0] if platform else jax.devices()[0]


def float_dtype(name: str) -> np.dtype:
    if name not in ("float64", "float32"):
        raise ValueError(f"dtype must be 'float64' or 'float32', not {name!r}")
    return np.dtype(name)


def chunk_lengths(n_steps: int, chunk_steps: int, every: int) -> list[int]:
    """Split n_steps into compiled chunks, each a whole number of ``every`` steps."""
    if n_steps < 1 or every < 1 or n_steps % every:
        raise ValueError(f"n_steps ({n_steps}) must be a positive multiple of record_every ({every})")
    c = max(every, chunk_steps - chunk_steps % every)
    full, rest = divmod(n_steps, c)
    return [c] * full + ([rest] if rest else [])
