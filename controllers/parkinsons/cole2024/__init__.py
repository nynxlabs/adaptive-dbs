"""SAFE-OPT, Bayesian optimization with a learned safety limit (Cole et al. 2024). Needs scipy (the `bo` extra)."""
from .safe_opt import Choices, FitSetup, Hyper, HyperPrior, NoSafeAmplitude, SafeOpt

__all__ = ["Choices", "FitSetup", "Hyper", "HyperPrior", "NoSafeAmplitude", "SafeOpt"]
