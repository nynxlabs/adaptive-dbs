"""Model-free control of beta (Join, Orłowski, Chaillet, Lowery, Mounier & Fliess 2025); see README.md."""
from .model_free_ip import IPConfig, ModelFreeIP, pi_gains

__all__ = ["IPConfig", "ModelFreeIP", "pi_gains"]
