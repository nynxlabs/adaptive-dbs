"""Bayesian optimization in blocks of trials (Dastin-van Rijn & Widge 2025). Needs scipy (the `bo` extra)."""
from .block_bo import RULES, BlockBO

__all__ = ["RULES", "BlockBO"]
