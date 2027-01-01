"""The measures Popovych & Tass 2018 adds: higher order parameters, burst rates, intervals, cluster shifts."""
from __future__ import annotations

import numpy as np


def phases(onsets: list[np.ndarray], grid_ms: np.ndarray) -> np.ndarray:
    """psi_j(t) mod 2 pi, cells x grid; nan before a cell's first onset and after its last."""
    out = np.full((len(onsets), len(grid_ms)), np.nan)
    for j, t in enumerate(onsets):
        if len(t) < 2:
            continue
        i = np.searchsorted(t, grid_ms, "right") - 1
        ok = (i >= 0) & (i < len(t) - 1)
        i = i[ok]
        out[j, ok] = 2 * np.pi * (grid_ms[ok] - t[i]) / (t[i + 1] - t[i])
    return out


def order_parameters(psi: np.ndarray, ks: tuple[int, ...] = (1, 2, 4), min_share: float = 0.95) -> tuple[dict, float]:
    """Eq. 5: {k: <R_k>} over the times at which `min_share` of the cells have a phase, and the share of
    such times. R_k averages over the cells that have one."""
    have = np.isfinite(psi)
    good = have.mean(axis=0) >= min_share
    if not good.any():
        return {k: float("nan") for k in ks}, 0.0
    p, h = np.where(have, psi, 0.0)[:, good], have[:, good]
    return {k: float((np.abs((np.exp(1j * k * p) * h).sum(axis=0)) / h.sum(axis=0)).mean()) for k in ks}, float(good.mean())


def burst_rates_hz(onsets: list[np.ndarray]) -> np.ndarray:
    """Each cell's average burst rate: bursts between its first and last onset over that time.
    Intervals that alternate leave an error of up to half their difference over the window (about 1e-4 Hz in 300 s)."""
    return np.array([1000.0 * (len(t) - 1) / (t[-1] - t[0]) if len(t) > 2 else np.nan for t in onsets])


def period_two(onsets: list[np.ndarray]) -> float:
    """How far the inter-burst intervals are from alternating between two values: the median
    |IBI_n+2 - IBI_n| over the median |IBI_n+1 - IBI_n|, averaged over cells. 0 for perfect alternation,
    about 1 for irregular intervals."""
    out = []
    for t in onsets:
        d = np.diff(t)
        if len(d) > 3 and (one := np.median(np.abs(np.diff(d)))) > 0:
            out.append(np.median(np.abs(d[2:] - d[:-2])) / one)
    return float(np.mean(out)) if out else float("nan")


def two_group_shift_ms(psi: np.ndarray, period_ms: float) -> tuple[float, float]:
    """Time shift between two halves of the ring, and how coherent each half is.

    The four sites' groups can pair up as neighbours in two ways, {1,2|3,4} and {4,1|2,3}; we take the one
    whose halves are more in phase within themselves (our choice). The shift is the mean phase
    difference of the halves' mean fields, from 0 to half a period."""
    n = len(psi)
    z = np.where(np.isfinite(psi), np.exp(1j * np.nan_to_num(psi)), 0.0)
    best = (float("nan"), -1.0)
    for roll in (0, n // 4):
        r = np.roll(z, roll, axis=0)
        a, b = r[:n // 2].mean(axis=0), r[n // 2:].mean(axis=0)
        within = float((np.abs(a) + np.abs(b)).mean() / 2)
        if within > best[1]:
            best = (float(abs(np.angle((a * np.conj(b)).mean())) / (2 * np.pi) * period_ms), within)
    return best
