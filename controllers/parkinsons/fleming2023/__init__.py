"""Two PI controllers of DBS amplitude that take turns, and a third on pulse width (Fleming, Senneff & Lowery 2023); see README.md."""
from .multivariable import MultivariableController

__all__ = ["MultivariableController"]
