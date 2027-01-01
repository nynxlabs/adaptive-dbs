"""van Albada & Robinson 2009 mean-field basal ganglia-thalamocortical model (BGTCS).

Our implementation, written from the papers (van Albada & Robinson 2009, J Theor Biol 257:642;
van Albada, Gray, Drysdale & Robinson 2009, J Theor Biol 257:664; read from the authors' arXiv
postings 1801.01822 and 1801.01821). Values cite the pawtrace spec items they come from.
"""
from .params import IDX, POPS, Params, full_parkinsonian, healthy
from .fixed_point import fixed_point, loop_gains
from .model import BGTCS

__all__ = ["IDX", "POPS", "Params", "healthy", "full_parkinsonian", "fixed_point", "loop_gains", "BGTCS", "build"]


def build(params, n=None, *, backend="numpy", **kw):
    """The plant on a backend: "numpy" (BGTCS, the reference and the default) or "jax" (BGTCSJax,
    optional: `uv sync --group gpu`; also takes one Params per lane, per-lane noise seeds, dtype and
    platform). ``kw`` (dt, noise_sd, rng, phi_n, method, ...) goes to the class."""
    if backend == "numpy":
        return BGTCS(params, n=1 if n is None else n, **kw)
    if backend == "jax":
        from .jaxfield import BGTCSJax  # jax is imported only here
        return BGTCSJax(params, n, **kw)
    raise ValueError(f"backend must be 'numpy' or 'jax', not {backend!r}")
