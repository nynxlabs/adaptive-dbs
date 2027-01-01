"""The paper's measures: burst phases, the order parameter (Eq. 5) and LFP burst lengths."""
from __future__ import annotations

import numpy as np


def burst_onsets(times_ms: np.ndarray, cells: np.ndarray, n: int, min_silence_ms: float) -> list[np.ndarray]:
    """Per cell, the first spike of each burst: a spike with at least
    `min_silence_ms` of silence before it (the rule is ours: we didn't find one in the paper). A cell's
    first recorded spike isn't counted, since the silence before it is unknown."""
    order = np.lexsort((times_ms, cells))
    t, c = times_ms[order], cells[order]
    out = []
    for j in range(n):
        s = t[np.searchsorted(c, j):np.searchsorted(c, j, "right")]
        out.append(s[1:][np.diff(s) >= min_silence_ms] if len(s) > 1 else np.zeros(0))
    return out


def order_parameter(onsets: list[np.ndarray], grid_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eq. (5) on a time grid: (R, how many cells have a phase there).

    A cell's phase grows linearly by 2 pi between consecutive burst onsets, so it's
    undefined before its first onset and after its last. R averages over the cells that have one
    (our choice); the count says how many.
    """
    z = np.zeros(len(grid_ms), dtype=complex)
    m = np.zeros(len(grid_ms), dtype=int)
    for t in onsets:
        if len(t) < 2:
            continue
        i = np.searchsorted(t, grid_ms, "right") - 1
        ok = (i >= 0) & (i < len(t) - 1)
        i = i[ok]
        z[ok] += np.exp(2j * np.pi * (grid_ms[ok] - t[i]) / (t[i + 1] - t[i]))
        m[ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(z) / m, m


def ring_turns(onsets: list[np.ndarray], grid_ms: np.ndarray) -> np.ndarray:
    """Whole turns the burst phase makes round the ring of cells at each grid time: the phase step
    from every cell to the next, each wrapped to (-1/2, 1/2] turn, summed over the closed ring. 0
    without a travelling wave; nan where any cell has no phase. The measure is ours."""
    ph = np.full((len(onsets), len(grid_ms)), np.nan)          # in turns
    for j, t in enumerate(onsets):
        if len(t) < 2:
            continue
        i = np.searchsorted(t, grid_ms, "right") - 1
        ok = (i >= 0) & (i < len(t) - 1)
        ph[j, ok] = (grid_ms[ok] - t[i[ok]]) / (t[i[ok] + 1] - t[i[ok]])
    step = np.roll(ph, -1, axis=0) - ph
    return np.round((step - np.ceil(step - 0.5)).sum(axis=0))


def lfp_period_ms(lfp: np.ndarray, dt_ms: float, band_hz: tuple[float, float] = (4.0, 35.0)) -> float:
    """Period at the largest peak of the raw LFP's spectrum inside `band_hz` (Hann window). Read
    from the raw LFP on purpose: the filtered one is tuned to the printed period (Eq. 6), so
    reading it there would bring that period back."""
    x = (lfp - lfp.mean()) * np.hanning(len(lfp))
    f = np.fft.rfftfreq(len(x), dt_ms / 1000.0)
    a = np.where((f >= band_hz[0]) & (f <= band_hz[1]), np.abs(np.fft.rfft(x)), 0.0)
    return float(1000.0 / f[np.argmax(a)]) if a.any() else float("nan")


def lfp_burst_lengths(r: np.ndarray, dt_ms: float = 10.0, window_ms: float = 400.0,
                      upper: float = 75.0, lower: float = 65.0) -> np.ndarray:
    """Lengths (s) of the LFP bursts, from the order parameter's time course.

    `r` is R(t) on a 10 ms grid; it's smoothed by a 400 ms moving average, a burst starts when the
    result crosses its 75th percentile upwards and ends when it crosses its 65th downwards. Bursts
    cut by either end of the recording are left out (our choice).
    """
    w = int(round(window_ms / dt_ms))
    s = np.convolve(r, np.ones(w) / w, "valid")
    hi, lo = np.percentile(s, upper), np.percentile(s, lower)
    out, start, below = [], None, False
    for i, v in enumerate(s):
        if start is None:
            if v < hi:
                below = True
            elif below:
                start = i
        elif v < lo:
            out.append((i - start) * dt_ms / 1000.0)
            start, below = None, True
    return np.array(out)
