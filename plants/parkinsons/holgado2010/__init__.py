"""Delayed STN-GPe firing-rate plant (Nevado-Holgado, Terry & Bogacz 2010), as Join et al. 2025 prints it. See README.md."""
from .model import STNGPeRate, fixed_point, sigmoid
from .params import Params

__all__ = ["Params", "STNGPeRate", "build", "fixed_point", "sigmoid"]


def build(params=None, lanes=1, *, backend="numpy", **kw):
    """The plant on a backend: "numpy" (STNGPeRate, the reference and the default) or "jax"
    (STNGPeRateJax, optional: `uv sync --group gpu`; also takes one Params per lane, dtype and
    platform). ``kw`` (p0, u2_0, ...) goes to the class."""
    if backend == "numpy":
        return STNGPeRate(params, lanes=lanes, **kw)
    if backend == "jax":
        from .jaxrate import STNGPeRateJax  # jax is imported only here
        many = params is not None and not isinstance(params, Params)
        return STNGPeRateJax(params, lanes=None if many and lanes == 1 else lanes, **kw)
    raise ValueError(f"backend must be 'numpy' or 'jax', not {backend!r}")
