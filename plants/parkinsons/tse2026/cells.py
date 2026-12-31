"""Single cells under periodic inhibition and the time-to-spike map (Eq. 2-6; S1 Appendix).

`t_in` is the time from a spike to the middle of its inhibition-on epoch, in [-T/4, 3T/4). Square
inhibition is on for half of each period around that middle; the sinusoidal version peaks there. The
voltage is integrated by RK4 on steps that end exactly where square inhibition switches, and the spike
time is found inside its step by bisection. We didn't find a solver in the paper: these
are our choices.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from .params import Cell

MODELS = ("LIF", "QIF", "EIF")
SHAPES = ("square", "sine")
STEPS = 400             # RK4 steps per half period
MAX_PERIODS = 4         # a cell that needs longer than this counts as not firing


@nb.njit(cache=True)
def _dv(v, inhibition, kind, i, d, vt):
    if kind == 0:
        return i - v - inhibition
    if kind == 1:
        return i + v * v - inhibition
    return i - v + d * math.exp((v - vt) / d) - inhibition


@nb.njit(cache=True)
def _rk4(v, t, h, on, kind, i, a, period, d, vt, sine, t_in):
    if sine:
        w = 2.0 * math.pi / period
        u0 = a * (math.cos(w * (t - t_in)) + 1.0)
        um = a * (math.cos(w * (t + 0.5 * h - t_in)) + 1.0)
        u1 = a * (math.cos(w * (t + h - t_in)) + 1.0)
    else:
        u0 = um = u1 = a if on else 0.0
    k1 = _dv(v, u0, kind, i, d, vt)
    k2 = _dv(v + 0.5 * h * k1, um, kind, i, d, vt)
    k3 = _dv(v + 0.5 * h * k2, um, kind, i, d, vt)
    k4 = _dv(v + h * k3, u1, kind, i, d, vt)
    return v + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@nb.njit(cache=True)
def _tts(t_in, kind, i, a, period, vr, vth, d, vt, sine, steps):
    v, t, half = vr, 0.0, 0.5 * period
    # the spike sits in the on epoch around t_in when |t_in| < T/4, else in the off epoch before it
    on = t_in < 0.25 * period
    end = t_in + 0.25 * period if on else t_in - 0.25 * period
    for _ in range(2 * MAX_PERIODS + 1):
        n = max(1, int(math.ceil(steps * (end - t) / half)))
        h = (end - t) / n
        for k in range(n):
            s = t + k * h
            new = _rk4(v, s, h, on, kind, i, a, period, d, vt, sine, t_in)
            if not new < vth:           # also catches an overflow past the threshold
                lo, hi = 0.0, h
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if _rk4(v, s, mid, on, kind, i, a, period, d, vt, sine, t_in) < vth:
                        lo = mid
                    else:
                        hi = mid
                return s + hi
            v = new
        t, end, on = end, end + half, not on
    return np.nan


@nb.njit(cache=True)
def _curve(grid, kind, i, a, period, vr, vth, d, vt, sine, steps):
    out = np.empty(len(grid))
    for k in range(len(grid)):
        out[k] = _tts(grid[k], kind, i, a, period, vr, vth, d, vt, sine, steps)
    return out


def _args(cell: Cell, shape: str, steps: int):
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}")
    if cell.model == "EIF" and not cell.slope > 0:
        raise ValueError("an EIF cell needs a slope above 0")
    return (MODELS.index(cell.model), cell.current, cell.a, cell.period, cell.v_reset, cell.v_th,
            cell.slope, cell.v_t, shape == "sine", steps)


def time_to_spike(cell: Cell, t_in, shape: str = "square", steps: int = STEPS) -> np.ndarray:
    """TTS(t_in): time from a spike to the next one; NaN when none comes within `MAX_PERIODS`."""
    grid = np.atleast_1d(np.asarray(t_in, float))
    if np.any(grid < -0.25 * cell.period) or np.any(grid > 0.75 * cell.period):
        raise ValueError("t_in must lie in [-T/4, 3T/4]")
    return _curve(grid, *_args(cell, shape, steps))


def fixed_points(cell: Cell, shape: str = "square", grid: int = 121, steps: int = STEPS) -> list[tuple[float, bool]]:
    """Locked states (TTS = T) as (phase in degrees, stable), in order of phase. Stable: 0 < TTS' < 2.
    A sign change where TTS jumps, not crosses, is not a fixed point."""
    period = cell.period
    f = lambda x: float(time_to_spike(cell, x, shape, steps)[0]) - period  # noqa: E731
    x = np.linspace(-0.25 * period, 0.75 * period, grid)
    g = time_to_spike(cell, x, shape, steps) - period
    found = []
    for k in range(grid - 1):
        if not (np.isfinite(g[k]) and np.isfinite(g[k + 1])) or g[k + 1] == 0.0 or g[k] * g[k + 1] > 0.0:
            continue
        lo, hi, side = x[k], x[k + 1], g[k]
        for _ in range(50):
            if side == 0.0:
                break
            mid = 0.5 * (lo + hi)
            y = f(mid)
            if not np.isfinite(y):
                break
            lo, hi = (mid, hi) if y * side > 0.0 else (lo, mid)
        root = lo if side == 0.0 else 0.5 * (lo + hi)
        if not abs(f(root)) < 1e-6 * period:
            continue
        e = 1e-4 * period
        left, right = max(root - e, x[0]), min(root + e, x[-1])
        slope = (f(right) - f(left)) / (right - left)
        found.append((360.0 * root / period, bool(0.0 < slope < 2.0)))
    return found


def spike_phases(cell: Cell, spikes: int, shape: str = "square", steps: int = STEPS) -> np.ndarray:
    """Phases (degrees, in [-90, 270)) of successive spikes, from the paper's start: at `v_reset` at t = 0, as
    square inhibition switches on, whose middle is then T/4 away, or as sinusoidal inhibition peaks (Eq. 5, 6; S4 Fig)."""
    t_in, period, out = 0.0 if shape == "sine" else 0.25 * cell.period - 1e-12, cell.period, []
    for _ in range(spikes):
        tts = float(time_to_spike(cell, t_in, shape, steps)[0])
        if not np.isfinite(tts):
            break
        t_in = (t_in - tts + 0.25 * period) % period - 0.25 * period
        out.append(360.0 * t_in / period)
    return np.array(out)


def lif_locked_t_in(cell: Cell) -> float:
    """S1 Appendix, Eq. A2: the LIF cell's locked `t_in` for v_reset = 0 and v_th = 1. This only
    evaluates the formula; `fixed_points` checks that the state exists and is stable. NaN when the expression has no value."""
    if cell.model != "LIF" or cell.v_reset != 0.0 or cell.v_th != 1.0:
        raise ValueError("Eq. A2 is for an LIF cell with v_reset = 0 and v_th = 1")
    e, i = math.exp, cell.current
    top = i * (e(0.75 * cell.period) - e(-0.25 * cell.period)) - e(0.75 * cell.period)
    return math.log(top / (cell.a * (1.0 - e(-0.5 * cell.period)))) if top > 0 else float("nan")
