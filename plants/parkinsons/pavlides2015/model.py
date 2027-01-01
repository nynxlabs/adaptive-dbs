"""The four delayed rate equations of Pavlides, Hogan & Bogacz 2015, Eq. 1:

    tau_S S' = F_S( w_CS E(t - T_CS) - w_GS G(t - T_GS) + C_adj + u ) - S
    tau_G G' = F_G( w_SG S(t - T_SG) - w_GG G(t - T_GG) - Str ) - G
    tau_E E' = F_E(-w_SC S(t - T_SC) - w_CC I(t - T_CC) + C ) - E
    tau_I I' = F_I( w_CC E(t - T_CC) ) - I

S = STN, G = GPe, E and I = cortical excitatory and inhibitory rates (spk/s). C_adj is the paper's
stand-in for the cortex when w_CS is blocked (Models, Fitting); u is ours, an input for stimulation, 0 in
the paper. F is the sigmoid of Eq. 2, or F(x) = x for the linear model of Fig. 5 (Results, connection weights).

The paper solves this with MATLAB's DDE23 (Models, Fitting). We take fixed-step RK4
with delayed states interpolated linearly between stored steps (our choice), so delays need not
be whole steps, only at least one step long. The history before t = 0 is constant (our choice).

Each lane has its own parameters, so blocks, sweeps and fits run side by side.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import astuple, fields

import numba
import numpy as np

# Eq. 2 is the activation of the delayed STN-GPe model in holgado2010 (M B / (B + e (M - B))),
# written differently
from ..holgado2010.model import sigmoid
from .params import Params

POPULATIONS = ("S", "G", "E", "I")
_FIELDS = [f.name for f in fields(Params)]
_I = {name: i for i, name in enumerate(_FIELDS)}
_DELAYS = ("T_CS", "T_GS", "T_SG", "T_GG", "T_SC", "T_CC")
_W = tuple(_I[k] for k in ("w_SG", "w_GS", "w_CS", "w_SC", "w_GG", "w_CC", "C", "Str", "C_adj"))
_TAU = tuple(_I[f"tau_{x}"] for x in POPULATIONS)
_M = tuple(_I[f"M_{x}"] for x in POPULATIONS)
_B = tuple(_I[f"B_{x}"] for x in POPULATIONS)

DT_MS = 0.1  # our choice


@numba.njit(cache=True)
def _f(x, M, B, linear):
    if linear:
        return x
    a = -4.0 * x / M
    if a > 700.0:
        return 0.0
    return M / (1.0 + (M - B) / B * np.exp(a))


@numba.njit(cache=True)
def _past(hist, k, pos_back, pop, lane):
    """Population `pop` at `pos_back` steps before step k (pos_back >= 0, linear interpolation)."""
    n = int(np.floor(pos_back))
    frac = pos_back - n
    L = hist.shape[0]
    a = hist[(k - n) % L, pop, lane]
    if frac == 0.0:
        return a
    return a + frac * (hist[(k - n - 1) % L, pop, lane] - a)


@numba.njit(cache=True)
def _advance(hist, k, n_steps, P, D, u, dt, linear, out, every, W, TAU, MM, BB):
    """n_steps RK4 steps from step k. hist[j % L, population, lane]; D = delays in steps, per lane."""
    L, _, lanes = hist.shape
    c = (0.0, 0.5, 0.5, 1.0)
    for j in range(lanes):
        wSG, wGS, wCS, wSC, wGG, wCC, C, Str, Cadj = [P[i, j] for i in W]
        tS, tG, tE, tI = [P[i, j] for i in TAU]
        MS, MG, ME, MI = [P[i, j] for i in MM]
        BS, BG, BE, BI = [P[i, j] for i in BB]
        dCS, dGS, dSG, dGG, dSC, dCC = D[0, j], D[1, j], D[2, j], D[3, j], D[4, j], D[5, j]
        uj = u[j]
        S, G, E, I = hist[k % L, 0, j], hist[k % L, 1, j], hist[k % L, 2, j], hist[k % L, 3, j]
        for s in range(n_steps):
            q = k + s
            aS = aG = aE = aI = 0.0
            kS = kG = kE = kI = 0.0
            for m in range(4):
                h = c[m]
                x_S, x_G, x_E, x_I = S + h * dt * kS, G + h * dt * kG, E + h * dt * kE, I + h * dt * kI
                iS = wCS * _past(hist, q, dCS - h, 2, j) - wGS * _past(hist, q, dGS - h, 1, j) + Cadj + uj
                iG = wSG * _past(hist, q, dSG - h, 0, j) - wGG * _past(hist, q, dGG - h, 1, j) - Str
                iE = -wSC * _past(hist, q, dSC - h, 0, j) - wCC * _past(hist, q, dCC - h, 3, j) + C
                iI = wCC * _past(hist, q, dCC - h, 2, j)
                kS = (_f(iS, MS, BS, linear) - x_S) / tS
                kG = (_f(iG, MG, BG, linear) - x_G) / tG
                kE = (_f(iE, ME, BE, linear) - x_E) / tE
                kI = (_f(iI, MI, BI, linear) - x_I) / tI
                g = dt / 6.0 if m == 0 or m == 3 else dt / 3.0
                aS += g * kS
                aG += g * kG
                aE += g * kE
                aI += g * kI
            S += aS
            G += aG
            E += aE
            I += aI
            r = (q + 1) % L
            hist[r, 0, j], hist[r, 1, j], hist[r, 2, j], hist[r, 3, j] = S, G, E, I
            if (s + 1) % every == 0:
                i = (s + 1) // every - 1
                out[i, 0, j], out[i, 1, j], out[i, 2, j], out[i, 3, j] = S, G, E, I


class RateNetwork:
    """Eq. 1 for one or more lanes, stepped at `dt` ms.

    `history`: the state for t <= 0, one value or one per population (S, G, E, I), in spk/s.
    """

    def __init__(self, params: Params | Sequence[Params], *, dt: float = DT_MS, linear: bool = False,
                 history: float | Sequence[float] = 0.0):
        self.params = [params] if isinstance(params, Params) else list(params)
        self.dt, self.linear, self.lanes = float(dt), bool(linear), len(self.params)
        self._P = np.array([astuple(p) for p in self.params], dtype=float).T.copy()
        self._D = np.array([[getattr(p, d) / dt for p in self.params] for d in _DELAYS])
        self._D = np.where(np.abs(self._D - np.round(self._D)) < 1e-9, np.round(self._D), self._D)
        if (self._D < 1.0).any():
            raise ValueError(f"every delay must be at least one step ({dt} ms)")
        x0 = np.broadcast_to(np.asarray(history, dtype=float), (4,))
        self._hist = np.empty((int(np.ceil(self._D.max())) + 2, 4, self.lanes))
        self._hist[:] = x0[None, :, None]
        self.k = 0

    @property
    def t_ms(self) -> float:
        return self.k * self.dt

    @property
    def state(self) -> np.ndarray:
        """(4, lanes): S, G, E, I now."""
        return self._hist[self.k % len(self._hist)].copy()

    def advance(self, n_steps: int, u: float | np.ndarray = 0.0, every: int = 1) -> np.ndarray:
        """n_steps with the STN input `u` held (spk/s, inside F_S). Returns every `every`-th state,
        shape (n_steps // every, 4, lanes)."""
        out = np.empty((n_steps // every, 4, self.lanes))
        u = np.broadcast_to(np.asarray(u, dtype=float), (self.lanes,)).copy()
        _advance(self._hist, self.k, n_steps, self._P, self._D, u, self.dt, self.linear, out, every,
                 _W, _TAU, _M, _B)
        self.k += n_steps
        return out


def simulate(params: Params | Sequence[Params], t_ms: float, *, every: int = 10, dt: float = DT_MS,
             linear: bool = False, history: float | Sequence[float] = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(t, x): times in ms and rates of shape (samples, 4, lanes) from t = 0 to t_ms."""
    net = RateNetwork(params, dt=dt, linear=linear, history=history)
    x = net.advance(int(round(t_ms / dt)), every=every)
    return dt * every * np.arange(1, len(x) + 1), x


BLOCKS = ("w_SG", "w_GS", "w_CS", "Str", "w_SC")


def block(p: Params, what: str, mean_E: float | None = None) -> Params:
    """Block one connection (Models, Fitting; Fig. 3). Blocking w_CS needs the intact model's mean E rate: the
    STN then gets C_adj = w_CS * mean_E, so its average drive stays (Models, Fitting)."""
    if what not in BLOCKS:
        raise ValueError(f"can block {BLOCKS}, not {what!r}")
    if what == "w_CS":
        if mean_E is None:
            raise ValueError("blocking w_CS needs mean_E, the intact model's average E rate")
        return p.with_(w_CS=0.0, C_adj=p.w_CS * float(mean_E))
    return p.with_(**{what: 0.0})


__all__ = ["BLOCKS", "DT_MS", "POPULATIONS", "RateNetwork", "block", "sigmoid", "simulate"]
