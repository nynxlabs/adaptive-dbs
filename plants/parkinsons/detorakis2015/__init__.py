"""Delayed neural field STN-GPe plant (Detorakis, Chaillet, Palfi & Senova 2015). See README.md."""
from .model import (
    STNGPeField,
    alpha_profile,
    delay_steps,
    sigmoid,
    silence,
    unit_kernels,
    w22_l2_norm,
)
from .params import L_MM, Params, Sweep, nominal

__all__ = [
    "L_MM",
    "Params",
    "STNGPeField",
    "Sweep",
    "alpha_profile",
    "build",
    "delay_steps",
    "nominal",
    "sigmoid",
    "silence",
    "unit_kernels",
    "w22_l2_norm",
]


def build(params=None, lanes=1, *, backend="numpy", **kw):
    """The plant on a backend: "numpy" (STNGPeField, the reference and the default) or "jax"
    (STNGPeFieldJax, optional: `uv sync --group gpu`; also takes one Params per lane, dtype and
    platform). ``kw`` (seed, K, alpha, ...) goes to the class."""
    if backend == "numpy":
        return STNGPeField(params, lanes=lanes, **kw)
    if backend == "jax":
        from .jaxfield import STNGPeFieldJax  # jax is imported only here
        many = params is not None and not isinstance(params, Params)
        return STNGPeFieldJax(params, lanes=None if many and lanes == 1 else lanes, **kw)
    raise ValueError(f"backend must be 'numpy' or 'jax', not {backend!r}")
