"""Pulse shapes (Rosenblum 2020, Figs. 3 and 9), as multiples of the pulse strength, one value per control period."""
from __future__ import annotations

import numpy as np


def _steps(duration_s: float, period_s: float, name: str) -> int:
    n = round(duration_s / period_s)
    if n < 0 or abs(n * period_s - duration_s) > 1e-9 * max(1.0, duration_s):
        raise ValueError(f"{name} = {duration_s} s is not a whole number of {period_s} s control periods")
    return n


def rectangular(width_s: float, gap_s: float, period_s: float) -> np.ndarray:
    """One pulse, then the shortest pause before the next one can start (Fig. 3)."""
    return np.r_[np.ones(_steps(width_s, period_s, "width_s")), np.zeros(_steps(gap_s, period_s, "gap_s"))]


def charge_balanced(width_s: float, gap_s: float, period_s: float, *, delay_s: float, balance_s: float,
                    pulses: int = 1) -> np.ndarray:
    """`pulses` narrow pulses `gap_s` apart, a pause `delay_s`, then one pulse of the opposite sign lasting
    `balance_s` whose charge cancels theirs, then `gap_s` of pause (Fig. 9)."""
    if pulses < 1:
        raise ValueError("at least one narrow pulse")
    narrow = rectangular(width_s, gap_s, period_s)
    on, wide = _steps(width_s, period_s, "width_s"), _steps(balance_s, period_s, "balance_s")
    if not wide:
        raise ValueError("balance_s must be positive")
    train = np.tile(narrow, pulses)[:pulses * len(narrow) - (len(narrow) - on)]  # no pause after the last one
    return np.r_[train, np.zeros(_steps(delay_s, period_s, "delay_s")), np.full(wide, -pulses * on / wide),
                 np.zeros(len(narrow) - on)]
