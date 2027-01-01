"""The two scores of Fleming, Senneff & Lowery (2023), J Neural Eng 20:056029, §2.4, Eq. 13-14.

Written from the paper only (CC BY 4.0). The mean error is half-wave rectified and divided by the
error with DBS off, as §2.4 describes it.
"""
from __future__ import annotations

import numpy as np

from adapters.interface import Pulses
from adapters.metrics import energy_per_s

ELECTRODE_KOHM = 0.5                         # §2.4
_REF_MA, _REF_MS, _REF_HZ = 2.5, 0.060, 130  # §2.4: the open-loop reference
REFERENCE_POWER_UW = ELECTRODE_KOHM * _REF_MA ** 2 * _REF_MS * _REF_HZ  # 24.4 uW


def mean_error(biomarker, target: float, dbs_off) -> float:
    """Mean half-wave rectified error of `biomarker` over a period, relative to `dbs_off`'s
    (evenly sampled values of the same signal and period). 1 = as with DBS off, 0 = at or below target."""
    def rectified(b):
        return float(np.mean(np.maximum(np.asarray(b, dtype=float) - target, 0.0))) / target

    off = rectified(dbs_off)
    if off == 0:
        raise ValueError("the DBS-off signal never exceeds the target, so the ratio is undefined")
    return rectified(biomarker) / off


def mean_power_uW(pulses: Pulses, duration_s: float) -> float:
    """Eq. (14) for rectangular pulses in mA and ms: Z_E times the mean squared current, in uW."""
    return ELECTRODE_KOHM * energy_per_s(pulses, duration_s)


def normalized_power(pulses: Pulses, duration_s: float) -> float:
    """Mean power relative to open-loop DBS at 2.5 mA, 60 us, 130 Hz."""
    return mean_power_uW(pulses, duration_s) / REFERENCE_POWER_UW
