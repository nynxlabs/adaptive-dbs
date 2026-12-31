"""Two identical phase neurons under one repeated stimulus (Section 3.1, Eq. 1), on the pair code of
`plants/parkinsons/zimet2025/pairs.py`."""
from __future__ import annotations

import numpy as np

from adapters.phase_response import PhaseResponse
from plants.parkinsons.zimet2025 import run_pair


def phase_difference(prc: PhaseResponse, u: np.ndarray, duration_ms: float, phi0: float, cycles: int) -> tuple[np.ndarray, np.ndarray]:
    """(t in ms, theta_2 - theta_1 in rad) over `cycles` cycles. `u`: one cycle, evenly sampled over [0, duration],
    an odd number of samples."""
    run = run_pair(prc, u, duration_ms, phi0, cycles)
    return run.t_ms, run.phi


def fitted_exponent(t_ms: np.ndarray, phi: np.ndarray) -> float:
    """Lambda_fit (1/ms): slope of the least-squares line through log(phi) (Section 3.1)."""
    return float(np.polyfit(t_ms, np.log(phi), 1)[0])
