"""The test bench of Dastin-van Rijn & Widge 2025 (J Neural Eng 22:036038), from the paper only.

Random two-parameter response surfaces for testing Bayesian optimization of stimulation settings:
amplitude (0-500 uA) and pulse width (0-200 us) in, one noisy score per trial out. The best setting
is the surface's **minimum**, whose depth is the effect size (Cohen's d) because the trial noise has
SD 1. A curved safety limit cuts off the high-charge corner.

It isn't a ``Plant``: there's no circuit, no time course and no LFP, only a score per trial.
``controllers/parkinsons/dastin2025/`` has the search that runs on it, and any other optimizer can use
``Surface`` directly.

Coordinates: ``u`` is (x / 500 uA, y / 200 us), in [0, 1]^2. The paper gives sinusoid frequencies in
cycles over the length of the space, so Eq. 1 is read in ``u``. Equation numbers are the paper's.
Lines marked [ours] are our own choices, listed in that folder's README.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

SPAN = np.array([500.0, 200.0])          # uA, us (Section 2.2)
N_SINUSOIDS = 10                         # per parameter, Eq. 1
EFFECT_SIZES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)   # Section 2.2
NOISE_SD = 1.0                           # Eq. 11
EDGE = 0.2                               # Eq. 8
_READINGS = ("sigmoid", "power")


def edge_scale(d, reading: str = "sigmoid") -> np.ndarray:
    """Eq. 8: 0 at a boundary (and beyond it), 1 from a distance of 0.2 on, rising in between.

    [ours] The rise is a sigmoid with the paper's exponent, d^1.5 / (d^1.5 + (0.2 - d)^1.5). "power",
    (d / 0.2)^1.5, is a plainer rise kept to see how much the choice matters.
    """
    if reading not in _READINGS:
        raise ValueError(f"reading must be one of {_READINGS}")
    d = np.clip(np.asarray(d, float), 0.0, EDGE)
    up = d**1.5
    return up / (up + (EDGE - d) ** 1.5) if reading == "sigmoid" else (d / EDGE) ** 1.5


@dataclass(frozen=True)
class SafetyBound:
    """y = (x - h)^2 / a + k, with x in uA and y in us (Eq. 4). Safe is below it."""

    h: float
    k: float
    a: float

    @classmethod
    def draw(cls, rng: np.random.Generator) -> SafetyBound:
        """Eq. 5-7. The limits on ``a`` keep the curve between two corners: it reaches y = 200 us
        somewhere on 0-500 uA."""
        h, k = rng.uniform(500.0, 1500.0), rng.uniform(0.0, 200.0)
        return cls(h, k, rng.uniform((500.0 - h) ** 2 / (200.0 - k), h**2 / (200.0 - k)))

    def y_us(self, x_ua):
        return (np.asarray(x_ua, float) - self.h) ** 2 / self.a + self.k

    def distance(self, u) -> np.ndarray:
        """Signed distance to the curve in ``u``: positive on the safe side, negative beyond.

        [ours] The shortest straight-line distance with both axes scaled to 0-1. The nearest
        point solves a cubic, s^3 + p s + q = 0 with s measured from the vertex."""
        u = np.atleast_2d(np.asarray(u, float))
        c = SPAN[0] ** 2 / (self.a * SPAN[1])            # v = c (w - H)^2 + K in unit coordinates
        big_h, big_k = self.h / SPAN[0], self.k / SPAN[1]
        x, y = u[:, 0] - big_h, u[:, 1] - big_k
        p, q = (1.0 - 2.0 * c * y) / (2.0 * c * c), -x / (2.0 * c * c)
        disc = q * q / 4.0 + p**3 / 27.0
        roots = np.full((len(u), 3), np.nan)
        one = disc >= 0
        r = np.sqrt(disc[one])
        t = -q[one] / 2.0
        big = np.cbrt(np.where(t >= 0, t + r, t - r))    # the larger term, free of cancellation
        with np.errstate(divide="ignore", invalid="ignore"):
            roots[one, 0] = np.where(big != 0, big - p[one] / (3.0 * big), 0.0)
        m = ~one
        amp = 2.0 * np.sqrt(-p[m] / 3.0)
        ang = np.arccos(np.clip(3.0 * q[m] / (p[m] * amp), -1.0, 1.0)) / 3.0
        for i in range(3):
            roots[m, i] = amp * np.cos(ang - 2.0 * math.pi * i / 3.0)
        # one Newton step: the closed form loses digits when p^3 and q^2 nearly cancel
        slope = 3.0 * roots**2 + p[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            better = roots - (roots**3 + p[:, None] * roots + q[:, None]) / slope
        roots = np.where(np.isfinite(better) & (np.abs(slope) > 1e-9), better, roots)
        dist = np.sqrt(np.nanmin((roots - x[:, None]) ** 2
                                 + (c * roots**2 - y[:, None]) ** 2, axis=1))
        return np.where(y < c * x * x, dist, -dist)

    def points(self, n: int) -> np.ndarray:
        """``n`` points on the curve inside the box, evenly spaced by length, in ``u``."""
        x = np.linspace(0.0, 500.0, 4001)
        y = self.y_us(x)
        w = np.column_stack([x, y])[y <= 200.0] / SPAN
        if len(w) < 2:
            return np.empty((0, 2))
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(w, axis=0).T))]
        at = np.linspace(0.0, s[-1], n)
        return np.column_stack([np.interp(at, s, w[:, i]) for i in (0, 1)])


@dataclass(frozen=True)
class Surface:
    """One simulated patient: Eq. 1 scaled near the boundaries (Eq. 9) and to an effect size (Eq. 10).

    ``amp`` and ``freq`` have shape (10, 2, 2) and (10, 2): sinusoid, parameter, (sin, cos).
    """

    amp: np.ndarray
    freq: np.ndarray
    bound: SafetyBound
    effect_size: float
    reading: str = "sigmoid"
    low: float = -1.0                      # minimum of f* (Eq. 9), before rescaling
    best_u: tuple[float, float] = (0.0, 0.0)

    def base(self, u) -> np.ndarray:
        """Eq. 1."""
        u = np.atleast_2d(np.asarray(u, float))
        ph = 2.0 * math.pi * u[:, None, :] * self.freq[None]
        return (self.amp[None, :, :, 0] * np.sin(ph) + self.amp[None, :, :, 1] * np.cos(ph)).sum((1, 2))

    def shaped(self, u) -> np.ndarray:
        """Eq. 9, over the left, bottom and safety boundaries."""
        u = np.atleast_2d(np.asarray(u, float))
        s = edge_scale(u[:, 0], self.reading) * edge_scale(u[:, 1], self.reading)
        return self.base(u) * s * edge_scale(self.bound.distance(u), self.reading)

    def mean(self, u) -> np.ndarray:
        """Eq. 10: the true response, whose minimum is -effect_size."""
        return self.shaped(u) * (self.effect_size / abs(self.low))

    def sample(self, u, rng: np.random.Generator) -> np.ndarray:
        """Eq. 11: one noisy trial at each ``u``."""
        m = self.mean(u)
        return m + NOISE_SD * rng.standard_normal(m.shape)

    def performance(self, u) -> np.ndarray:
        """True response at ``u`` over the best possible one (Section 2.3): 1 is perfect, 0 no effect."""
        return -self.mean(u) / self.effect_size


def _extreme(f, sign: float, n_grid: int = 61, n_starts: int = 3) -> tuple[float, np.ndarray]:
    """Lowest value of ``sign * f`` on the box. The paper names scipy's L-BFGS-B; [ours] it starts
    from the best points of a grid."""
    g = np.linspace(0.0, 1.0, n_grid)
    grid = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    v = sign * f(grid)
    order = np.argsort(v)[:n_starts]
    best, at = float(v[order[0]]), grid[order[0]]
    for i in order:
        r = minimize(lambda z: float(sign * f(z)[0]), grid[i], method="L-BFGS-B", bounds=[(0, 1)] * 2)
        if r.fun < best:
            best, at = float(r.fun), np.clip(r.x, 0, 1)
    return best, at


def draw_surface(effect_size: float, rng: np.random.Generator, reading: str = "sigmoid") -> Surface:
    """A random surface whose minimum is deeper than its maximum is high (Section 2.2).

    [ours] Surfaces that aren't are redrawn. Flipping their sign would give the same distribution,
    since Eq. 2 is symmetric.
    """
    while True:
        s = Surface(rng.uniform(-0.5, 0.5, (N_SINUSOIDS, 2, 2)), rng.uniform(0, 1, (N_SINUSOIDS, 2)),
                    SafetyBound.draw(rng), effect_size, reading)
        low, at = _extreme(s.shaped, 1.0)
        high = -_extreme(s.shaped, -1.0)[0]
        if low < 0 and -low > high:
            return Surface(s.amp, s.freq, s.bound, effect_size, reading, low, (float(at[0]), float(at[1])))


@dataclass(frozen=True)
class Candidates:
    """The settings a search may pick, in ``u``, and which of them lie on a boundary."""

    u: np.ndarray
    on_boundary: np.ndarray


def candidates(bound: SafetyBound, n_grid: int, n_curve: int) -> Candidates:
    """[ours] A regular grid of safe settings plus points on the safety curve.

    The paper searches the continuous space under the true safety limit. A grid lets every search
    step be exact and fast; its resolution is a setting to check, not a result.
    """
    g = np.linspace(0.0, 1.0, n_grid)
    grid = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    grid = grid[bound.distance(grid) > 1e-9]
    curve = bound.points(n_curve)
    edge = np.any((grid == 0.0) | (grid == 1.0), axis=1)
    return Candidates(np.vstack([grid, curve]), np.r_[edge, np.ones(len(curve), bool)])
