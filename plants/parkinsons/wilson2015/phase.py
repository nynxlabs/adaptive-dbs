"""The phase-reduced population of Wilson & Moehlis (2015): maps, densities, clusters.

    dtheta/dt = omega + f(theta) sum_n delta(t - n tau) + eps eta(t) Z(theta)          (Eq. 2)

theta is a phase in cycles, [0, 1). `f` is the phase change one pulse causes (cycles) and `Z` the response to
an infinitesimal input. We didn't find either as numbers in the paper, so both are required arguments here; neurons.py computes them.

Units: any time unit, the same for omega (cycles per time), tau (time) and eps (eps^2 Z^2 is cycles^2 per time).
The paper writes the theory with omega = 1; here omega stays general. The first pulse comes at t = tau (Eq. 3).
Densities live on M equal bins and are probabilities per cycle, so their mean is 1.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
from scipy.signal import find_peaks
from scipy.special import ndtr

Phase = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Curve:
    """A smooth function of phase with period 1, and its derivative."""

    f: Phase
    df: Phase

    def __call__(self, theta):
        return self.f(np.mod(theta, 1.0))

    def slope(self, theta):
        return self.df(np.mod(theta, 1.0))


def curve_from_samples(theta, values, *, monotone: bool = False) -> Curve:
    """A periodic curve through samples at increasing phases in [0, 1): a cubic spline, or with `monotone` a piecewise cubic that
    never overshoots its samples, for a curve that isn't quite periodic."""
    theta, values = np.asarray(theta, float), np.asarray(values, float)
    if theta[0] < 0 or theta[-1] >= 1 or np.any(np.diff(theta) <= 0):
        raise ValueError("phases must increase within [0, 1)")
    if monotone:
        s = PchipInterpolator(np.concatenate([theta - 1.0, theta, theta + 1.0]), np.tile(values, 3))
    else:
        s = CubicSpline(np.append(theta, theta[0] + 1.0), np.append(values, values[0]), bc_type="periodic")
    return Curve(s, s.derivative())


# ---------------------------------------------------------------- the map without noise


def lift(f: Curve, advance: float, m: int, s):
    """(g^(m)(s), its slope), not wrapped to [0, 1): Eqs. 3-4, g(s) = s + f(s + advance) + advance.

    `advance` = omega tau, the cycles between pulses. s is the phase just after a pulse.
    """
    s = np.asarray(s, float)
    slope = np.ones_like(s)
    for _ in range(m):
        before = s + advance
        slope = slope * (1.0 + f.slope(before))
        s = before + f(before)
    return s, slope


@dataclass(frozen=True)
class Locking:
    """The fixed points of g^(m), and which conditions of the paper's main theoretical result hold."""

    m: int
    stable: np.ndarray  # just after a pulse
    unstable: np.ndarray
    one_orbit: bool  # condition 1: exactly m stable points, all on one period-m orbit of g
    balanced: bool  # condition 2: m unstable points and no centres
    monotonic: bool  # condition 3

    @property
    def clustered(self) -> bool:
        """All three hold, so m equal clusters are guaranteed for small enough noise. If only `monotonic` fails, the paper's
        wider conditions 3a-3d may still hold; we don't test those."""
        return self.one_orbit and self.balanced and self.monotonic


def locking(f: Curve, advance: float, m: int, *, grid: int = 4000) -> Locking:
    """Find the fixed points of g^(m) between `grid` phases. Two closer together than 1/grid can be missed."""
    x = np.arange(grid + 1) / grid + 0.5 / grid
    y, slope = lift(f, advance, m, x)
    rise = y - x  # periodic; a fixed point is where it is a whole number
    roots = []
    for k in range(int(np.floor(rise.min())), int(np.ceil(rise.max())) + 1):
        h = rise - k
        for i in np.flatnonzero((h[:-1] < 0) != (h[1:] < 0)):
            roots.append(brentq(lambda s, k=k: float(lift(f, advance, m, s)[0]) - s - k, x[i], x[i + 1], xtol=1e-13))
    roots = np.sort(np.mod(roots, 1.0))
    size = np.abs(lift(f, advance, m, roots)[1]) if len(roots) else np.empty(0)
    centre = np.abs(size - 1.0) < 1e-6
    stable, unstable = roots[(size < 1) & ~centre], roots[(size > 1) & ~centre]
    return Locking(m, stable, unstable, one_orbit=len(stable) == m and _one_orbit(f, advance, stable),
                   balanced=len(unstable) == m and not centre.any(), monotonic=bool(slope.min() > 0))


def _distance(a, b):
    return np.abs(np.mod(np.asarray(a) - b + 0.5, 1.0) - 0.5)


def _one_orbit(f: Curve, advance: float, points: np.ndarray) -> bool:
    at, seen = 0, set()
    while at not in seen:
        seen.add(at)
        d = _distance(points, float(lift(f, advance, 1, points[at])[0]))
        at = int(np.argmin(d))
        if d[at] > 1e-6:
            return False
    return len(seen) == len(points)


def clusters(f: Curve, advance: float, max_m: int, **kw) -> int | None:
    """The number of clusters guaranteed for small enough noise, up to `max_m`; None if conditions 1-3 hold for none."""
    return next((m for m in range(1, max_m + 1) if locking(f, advance, m, **kw).clustered), None)


# ---------------------------------------------------------------- densities with noise


def bin_centres(M: int) -> np.ndarray:
    return (np.arange(M) + 0.5) / M


def variance(f: Curve, Z: Phase, omega: float, tau: float, eps: float, m: int, s, *, nodes: int = 32) -> np.ndarray:
    """Variance of the phase m pulses after starting at s (Eqs. 21-24). Gauss-Legendre over each interval."""
    s = np.asarray(s, float)
    u, w = np.polynomial.legendre.leggauss(nodes)
    u, w = 0.5 * tau * (u + 1.0), 0.5 * tau * w
    total = np.zeros_like(s)
    for _ in range(m):
        z = Z(np.mod(s[..., None] + omega * u, 1.0))
        # Eq. 22: every pulse multiplies what has built up so far, this interval's share included
        total = (total + (z**2 * w).sum(-1)) * (1.0 + f.slope(s + omega * tau)) ** 2
        s = lift(f, omega * tau, 1, s)[0]
    return eps**2 * total


def _columns(mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Column j: probability in each bin of a Gaussian (mean[j], var[j]) wrapped around the circle."""
    M = len(mean)
    sd = np.sqrt(var)
    if not np.all(sd > 0):
        raise ValueError("every phase needs some noise: a variance is zero")
    mean = np.mod(mean, 1.0)
    turns = int(np.ceil(8 * sd.max())) + 1
    edges = np.arange(-turns * M, (turns + 1) * M + 1)[:, None] / M
    mass = np.diff(ndtr((edges - mean) / sd), axis=0).reshape(2 * turns + 1, M, M).sum(0)
    return mass / mass.sum(0)


def stochastic_matrix(f: Curve, Z: Phase, omega: float, tau: float, eps: float, m: int, M: int) -> np.ndarray:
    """P_{m tau} (Eqs. 5-7): column j is where phase bin j ends up m pulses later, just after the pulse.

    Each bin starts at its centre. Raise M until the answer stops changing: the Gaussians have to be wider than a bin.
    """
    s = bin_centres(M)
    return _columns(lift(f, omega * tau, m, s)[0], variance(f, Z, omega, tau, eps, m, s))


def steady_state(P: np.ndarray) -> np.ndarray:
    """The density P leaves unchanged (Eq. 7), solved directly from (P - 1) v = 0 and sum(v) = 1."""
    M = len(P)
    A = P - np.eye(M)
    A[-1] = 1.0
    b = np.zeros(M)
    b[-1] = 1.0
    return np.linalg.solve(A, b) * M


def settling(P: np.ndarray) -> float:
    """The second largest eigenvalue in magnitude (Discussion): the closer to 1, the slower the population settles."""
    return float(np.sort(np.abs(np.linalg.eigvals(P)))[-2])


def density_before_pulse(after: np.ndarray, Z: Phase, omega: float, tau: float, eps: float) -> np.ndarray:
    """The density just before the next pulse, from the one just after a pulse: drift and noise for tau, no kick."""
    M = len(after)
    none = Curve(np.zeros_like, np.zeros_like)
    return stochastic_matrix(none, Z, omega, tau, eps, 1, M) @ after


def lyapunov(before: np.ndarray, f: Curve) -> float:
    """Average Lyapunov exponent per pulse (Eqs. 11-12). `before`: density before a pulse."""
    return float(np.mean(before * np.log(np.abs(1.0 + f.slope(bin_centres(len(before)))))))


def cluster_masses(density: np.ndarray, boundaries) -> np.ndarray:
    """Probability between successive boundaries (phases), going round from the smallest one."""
    M = len(density)
    b = np.sort(np.mod(boundaries, 1.0))
    cdf = np.interp(b, np.arange(M + 1) / M, np.append(0.0, np.cumsum(density) / M))
    return np.append(np.diff(cdf), density.mean() - cdf[-1] + cdf[0])


def trough_shares(phases, *, bins: int = 100, smooth: float = 0.02, depth: float = 0.1) -> np.ndarray:
    """Shares of a sampled population between the troughs of its phase histogram, going round. One entry per peak.
    Snapshots are pooled, so a group that comes back to a different phase in each snapshot is counted once per phase.

    The histogram is smoothed round the circle (Gaussian, sd `smooth` cycles). A peak counts if it stands at least `depth` above its
    deeper surroundings (prominence; the mean density is 1). We didn't find a rule in the paper: these settings are ours, chosen on
    made-up curves.
    """
    x = np.mod(np.ravel(phases), 1.0)
    x = x[~np.isnan(x)]
    h = np.histogram(x, bins=bins, range=(0.0, 1.0))[0] * bins / len(x)
    d = gaussian_filter1d(h, smooth * bins, mode="wrap")
    d = np.roll(d, -int(np.argmin(d)))  # start at the deepest trough, so that no peak is cut
    h = np.roll(h, -int(np.argmin(gaussian_filter1d(h, smooth * bins, mode="wrap"))))
    peaks = find_peaks(np.append(d, d[0]), prominence=depth)[0]
    if len(peaks) < 2:
        return np.ones(len(peaks))
    cuts = [0] + [a + int(np.argmin(d[a:b])) for a, b in zip(peaks[:-1], peaks[1:], strict=True)] + [bins]
    return np.array([h[a:b].sum() / bins for a, b in zip(cuts[:-1], cuts[1:], strict=True)])


# ---------------------------------------------------------------- a population of neurons


def simulate(f, Z: Phase, omega: float, tau: float, eps: float, theta0, pulses: int, rng: np.random.Generator, *,
             steps: int, common_input: Callable[[float], float] | None = None) -> np.ndarray:
    """Phases (pulses, N) just before each pulse of N uncoupled neurons (Eq. 2). Euler-Maruyama, `steps` per tau.

    `f(theta)` gets all N phases, so each neuron may have its own response (Eq. 8). `common_input(t)` is p of Eq. 41, the same for
    every neuron, added as p(t) Z(theta).
    """
    theta = np.array(theta0, float)
    dt = tau / steps
    out = np.empty((pulses, len(theta)))
    for n in range(pulses):
        for k in range(steps):
            z = Z(np.mod(theta, 1.0))
            p = common_input((n * steps + k) * dt) if common_input else 0.0
            theta += (omega + p * z) * dt + eps * np.sqrt(dt) * z * rng.standard_normal(len(theta))
        theta = np.mod(theta, 1.0)
        out[n] = theta
        theta = np.mod(theta + f(theta), 1.0)
    return out
