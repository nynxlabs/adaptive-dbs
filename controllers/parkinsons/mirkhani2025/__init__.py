"""Phase-locked pulses at a target phase (Mirkhani et al. 2025). See README.md."""
from .phase_crossing import REFRACTORY_CYCLES, PhaseLocked, PhaseTrigger, crossed, wrap

__all__ = ["REFRACTORY_CYCLES", "PhaseLocked", "PhaseTrigger", "crossed", "wrap"]
