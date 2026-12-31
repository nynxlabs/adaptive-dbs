"""The four-population rate model (Eq. 1), by fixed-step RK4.

We didn't find the solver, step or start in the paper: ours are RK4 at 0.1 ms and an explicit starting
vector, with rates before t = 0 held at the start. The delayed Proto rate at half steps comes from the
cubic through the stored rates and slopes.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from .params import POPS, RateParams

DT_MS = 0.1


@nb.njit(cache=True)
def _slope(r, delayed_proto, extra, a, b, c, drive, tau, w, stn_gate, out):
    for p in range(4):
        x = drive[p] + extra[p]
        for q in range(4):
            source = delayed_proto if (p == 0 and q == 1) else r[q]
            weight = w[p, q] * (stn_gate if (p == 1 and q == 0) else 1.0)
            x += weight * source
        out[p] = (-r[p] + a[p] / (1.0 + math.exp(-(b[p] * x + c[p])))) / tau[p]


@nb.njit(cache=True)
def _advance(rates, slopes, k0, k_end, extra, a, b, c, drive, tau, w, lag, dt, on_step):
    """Fill rates[k0+1 .. k_end] from rates[k0]; `extra` holds one row of added input per step."""
    k1, k2, k3, k4 = np.empty(4), np.empty(4), np.empty(4), np.empty(4)
    for k in range(k0, k_end):
        r, u = rates[k], extra[k - k0]
        gate = 1.0 if k >= on_step else 0.0
        j = k - lag
        if lag == 0:
            _slope(r, r[1], u, a, b, c, drive, tau, w, gate, k1)
            y = r + 0.5 * dt * k1
            _slope(y, y[1], u, a, b, c, drive, tau, w, gate, k2)
            y = r + 0.5 * dt * k2
            _slope(y, y[1], u, a, b, c, drive, tau, w, gate, k3)
            y = r + dt * k3
            _slope(y, y[1], u, a, b, c, drive, tau, w, gate, k4)
        else:
            if j < 0:
                d0 = dm = d1 = rates[0, 1]
            else:
                d0, d1 = rates[j, 1], rates[j + 1, 1]
                dm = 0.5 * (d0 + d1) + dt / 8.0 * (slopes[j, 0] - slopes[j, 1])
            _slope(r, d0, u, a, b, c, drive, tau, w, gate, k1)
            _slope(r + 0.5 * dt * k1, dm, u, a, b, c, drive, tau, w, gate, k2)
            _slope(r + 0.5 * dt * k2, dm, u, a, b, c, drive, tau, w, gate, k3)
            _slope(r + dt * k3, d1, u, a, b, c, drive, tau, w, gate, k4)
        rates[k + 1] = r + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        # Proto's slope at both ends of this step, under this step's input (the input may jump between steps)
        slopes[k, 0] = k1[1]
        d = rates[k + 1, 1] if lag == 0 else d1
        _slope(rates[k + 1], d, u, a, b, c, drive, tau, w, gate, k2)
        slopes[k, 1] = k2[1]


class RateModel:
    """`RateModel(params, start)`: rates in Hz, in the order of `POPS`, kept until `forget`."""

    def __init__(self, params: RateParams | None = None, start=(0.0, 0.0, 0.0, 0.0), dt_ms: float = DT_MS):
        self.params = p = params or RateParams()
        self.dt_ms = dt_ms
        rows = [p.populations[n] for n in POPS]
        self._const = [np.array([getattr(r, k) for r in rows], float) for k in ("a", "b", "c", "drive", "tau_ms")]
        if p.drive_proto is not None:
            self._const[3][1] = p.drive_proto
        w = np.zeros((4, 4))
        for (target, source), g in p.weights.items():
            w[POPS.index(target), POPS.index(source)] = g
        if p.g_proto_stn is not None:
            w[1, 0] = p.g_proto_stn
        self._w = w
        self._lag = self._steps(p.delay_ms, "delay_ms")
        self._on = self._steps(p.stn_on_ms, "stn_on_ms")
        start = np.asarray(start, float)
        if start.shape != (4,) or not np.all(np.isfinite(start)):
            raise ValueError("start needs four finite rates")
        self._n = 0                                 # index of the newest sample kept
        self._dropped = 0                           # samples forgotten before the oldest one kept
        self._rates, self._slopes = np.zeros((1024, 4)), np.zeros((1024, 2))     # grow by doubling
        self._rates[0] = start

    def _steps(self, ms: float, name: str) -> int:
        n = round(ms / self.dt_ms)
        if n < 0 or abs(n * self.dt_ms - ms) > 1e-9:
            raise ValueError(f"{name} must be a whole number of {self.dt_ms} ms steps, at least 0")
        return n

    @property
    def rates(self) -> np.ndarray:
        """Every sample since t = 0, the start included, or since the last `forget`."""
        return self._rates[: self._n + 1]

    @property
    def t_ms(self) -> float:
        return (self._dropped + self._n) * self.dt_ms

    def forget(self) -> None:
        """Drop the samples the model no longer needs, so that long runs don't keep them all."""
        old = self._n - self._lag
        if old > 0:
            for x in (self._rates, self._slopes):
                x[: self._lag + 1] = x[old : self._n + 1].copy()
            self._n, self._dropped = self._lag, self._dropped + old

    def run(self, ms: float, extra=None) -> np.ndarray:
        """Advance by `ms` and return the new samples, (steps, 4). `extra` is input added to I_p: one
        value per population, or one row per step."""
        n, k0 = self._steps(ms, "ms"), self._n
        u = np.zeros(4) if extra is None else np.asarray(extra, float)
        u = np.ascontiguousarray(np.broadcast_to(u, (n, 4)))
        while len(self._rates) < k0 + n + 1:
            self._rates = np.vstack([self._rates, np.zeros_like(self._rates)])
            self._slopes = np.vstack([self._slopes, np.zeros_like(self._slopes)])
        _advance(self._rates, self._slopes, k0, k0 + n, u, *self._const, self._w, self._lag, self.dt_ms, self._on - self._dropped)
        self._n = k0 + n
        return self._rates[k0 + 1 : k0 + n + 1].copy()


def oscillation(rates: np.ndarray, dt_ms: float) -> dict[str, float]:
    """Proto's amplitude and frequency and the STN's phase, over the samples given.

    Phase follows the paper: FFT of the demeaned rates, STN minus Proto at Proto's strongest frequency,
    in degrees within [-180, 180] (Methods, phase difference analysis). `amplitude` is Proto's
    peak-to-peak range, our choice: we didn't find a definition in the paper."""
    x = rates - rates.mean(axis=0)
    z = np.fft.rfft(x[:, :2], axis=0)
    k = 1 + int(np.argmax(np.abs(z[1:, 1])))
    phase = math.degrees(np.angle(z[k, 0] * np.conj(z[k, 1])))
    return {"amplitude": float(np.ptp(rates[:, 1])), "hz": 1000.0 * k / (len(rates) * dt_ms), "phase": phase}
