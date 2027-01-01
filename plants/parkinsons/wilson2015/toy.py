"""Made-up response curves for tests. They stand for no neuron and are not read off the paper's figures: never report a
result from them."""
import numpy as np

from .phase import Curve

W = 2.0 * np.pi


def pulse(m: int, a: float = 0.6, b: float = 0.25) -> Curve:
    """An m-lobed response plus a slower lobe that makes the lobes differ. a + b < 1 keeps the map monotonic."""
    return Curve(lambda t: (a / m * np.sin(m * W * t) + b * np.sin(W * t)) / W,
                 lambda t: a * np.cos(m * W * t) + b * np.cos(W * t))


def Z(t):
    return 1.0 + 0.5 * np.cos(W * np.asarray(t))
