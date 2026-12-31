"""Amplitude fields of a noisy oscillator around a stable focus in the plane (Duchet et al. 2021).

An amplitude field Omega(X) says how large the oscillation is at each point of phase space:

- **isostable** (`isostable_amplitude`, Eq. 4): from how the noiseless model converges to its fixed point;
- **Hilbert** (`HilbertField`, section 2.3): the average envelope of the noisy model's first variable, bin by bin.

`response_field` turns one into the change a pulse makes there (Gamma_0, section 3.3.1), and
`augmented_response` looks that change up along the noiseless trajectory for one period (Algorithm 1). The
controller `controllers/essential_tremor/duchet2021/phase_space.py` reads the result.

Everything takes the model as `drift(x)`: the noiseless dX/dt (per s) of states whose last axis has two entries.
Fields are arrays (first variable, second variable) on evenly spaced bin centres; NaN marks a bin without a value.

Source: the paper and its supplement (CC BY 4.0, doi 10.1088/1741-2552/abd90d); our implementation.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import hilbert

Drift = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Focus:
    """A stable focus: its position and the eigenvalue sigma + i omega with eigenvector a - i b (unit length)."""

    x: np.ndarray
    sigma: float
    omega: float
    a: np.ndarray
    b: np.ndarray

    @classmethod
    def from_jacobian(cls, x: np.ndarray, jacobian: np.ndarray) -> Focus:
        values, vectors = np.linalg.eig(np.asarray(jacobian, float))
        k = int(np.argmax(values.imag))
        if not (values[k].imag > 0 and values[k].real < 0):
            raise ValueError(f"not a stable focus: eigenvalues {values}")
        v = vectors[:, k] / np.linalg.norm(vectors[:, k])
        return cls(np.asarray(x, float), float(values[k].real), float(values[k].imag), v.real, -v.imag)

    @property
    def period_s(self) -> float:
        return 2.0 * np.pi / self.omega


def _amplitude(x: np.ndarray, t: float, focus: Focus) -> np.ndarray:
    """Eq. 4 for states `x` reached after `t` seconds."""
    d, a, b = x - focus.x, focus.a, focus.b
    g1, g2 = d[..., 0] * b[1] - d[..., 1] * b[0], d[..., 0] * a[1] - d[..., 1] * a[0]
    return np.exp(-focus.sigma * t) * np.hypot(g1, g2) / abs(b[1] * a[0] - b[0] * a[1])


def isostable_amplitude(drift: Drift, x: np.ndarray, focus: Focus, periods: float, *, rtol: float, atol: float,
                        rescaled: bool = False) -> np.ndarray:
    """r(X) of Eq. 4 after `periods` periods, with an explicit Runge-Kutta (4,5) method (the paper's full estimate).

    The tolerances are required: we didn't find the paper's. Raise `periods` until r stops changing, and no further:
    the error left in the end point is multiplied by exp(-sigma t).

    `rescaled` (ours) integrates y = exp(-sigma t) (x - x*) instead, with the same method. y doesn't decay, so the tolerances
    apply to r itself and nothing multiplies them afterwards. Only rounding still grows, by exp(-sigma t).
    """
    x = np.asarray(x, float)
    t = periods * focus.period_s
    if rescaled:
        def flow(s: float, y: np.ndarray) -> np.ndarray:
            shrink = np.exp(focus.sigma * s)
            return (drift(focus.x + shrink * y.reshape(x.shape)) / shrink).ravel() - focus.sigma * y

        sol = solve_ivp(flow, (0.0, t), (x - focus.x).ravel(), method="RK45", t_eval=[t], rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        return _amplitude(focus.x + sol.y[:, -1].reshape(x.shape), 0.0, focus)
    sol = solve_ivp(lambda _, y: drift(y.reshape(x.shape)).ravel(), (0.0, t), x.ravel(), method="RK45", t_eval=[t],
                    rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return _amplitude(sol.y[:, -1].reshape(x.shape), t, focus)


def isostable_amplitude_quick(drift: Drift, x: np.ndarray, focus: Focus, periods: float, dt_s: float) -> np.ndarray:
    """The paper's quick estimate: Eq. 4 with Euler's method at `dt_s`, for a whole number of steps.

    Its scale differs from the full estimate's by `euler_scale` (the paper notes that the scales differ, section 3.2).
    Comparing amplitudes within one field is unaffected near the focus.
    """
    x = np.array(x, float)
    steps = round(periods * focus.period_s / dt_s)
    for _ in range(steps):
        x = x + dt_s * drift(x)
    return _amplitude(x, steps * dt_s, focus)


def euler_scale(sigma: float, omega: float, periods: float, dt_s: float) -> float:
    """How much Euler's method inflates r near a focus: each step multiplies by |1 + lambda dt|, not exp(sigma dt)."""
    steps = round(periods * 2.0 * np.pi / omega / dt_s)
    return float(np.exp(steps * (np.log(np.hypot(1.0 + sigma * dt_s, omega * dt_s)) - sigma * dt_s)))


class HilbertField:
    """Averages the Hilbert amplitude of simulated trajectories in phase-space bins (section 2.3).

    `first`, `second`: evenly spaced bin centres. `centre`: "mean" removes each trajectory's own mean (the paper's
    mean-centered field); a number removes that value (its FP-centered field takes the fixed point).
    """

    CLIP = 0.005   # share of the samples dropped at each end
    SPAN = 4       # moving average, samples

    def __init__(self, first: np.ndarray, second: np.ndarray, centre: str | float = "mean"):
        self.axes, self.centre = (np.asarray(first, float), np.asarray(second, float)), centre
        self._shape = (len(first), len(second))
        self._sum, self.count = np.zeros(self._shape), np.zeros(self._shape, int)

    def add(self, x: np.ndarray) -> None:
        """One trajectory (samples, 2)."""
        signal = x[:, 0]
        envelope = np.abs(hilbert(signal - (signal.mean() if self.centre == "mean" else float(self.centre))))
        cut = round(self.CLIP * len(x))
        kernel = np.full(self.SPAN, 1.0 / self.SPAN)
        # all three are smoothed alike, so an even span leaves no offset between position and amplitude
        e, i, h = (np.convolve(v[cut:len(x) - cut], kernel, "valid") for v in (signal, x[:, 1], envelope))
        p, q = (np.rint((v - ax[0]) / (ax[1] - ax[0])).astype(int) for v, ax in zip((e, i), self.axes))
        ok = (p >= 0) & (p < self._shape[0]) & (q >= 0) & (q < self._shape[1])
        np.add.at(self._sum, (p[ok], q[ok]), h[ok])
        np.add.at(self.count, (p[ok], q[ok]), 1)

    @property
    def field(self) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return np.where(self.count > 0, self._sum / np.maximum(self.count, 1), np.nan)


def response_field(field: np.ndarray, first: np.ndarray, pulse: float) -> np.ndarray:
    """Gamma_0(X) = Omega(X + pulse along the first variable) - Omega(X). Negative means the pulse helps.

    A pulse is rarely a whole number of bins, so Omega is read by linear interpolation (ours: we
    didn't find the paper's rule). NaN where either end has no value.
    """
    bins = pulse / (first[1] - first[0])
    j = int(np.floor(bins + 1e-9))
    w = max(0.0, bins - j)

    def shifted(k: int) -> np.ndarray:
        out = np.full(field.shape, np.nan)
        n = len(first)
        src = np.arange(n) + k
        ok = (src >= 0) & (src < n)
        out[ok] = field[src[ok]]
        return out

    moved = shifted(j) if w < 1e-9 else (1.0 - w) * shifted(j) + w * shifted(j + 1)
    return moved - field


def same_coverage(field: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """`field` with the bins emptied where `reference` has none (section 3.4: the isostable field is masked so)."""
    return np.where(np.isnan(reference), np.nan, field)


def nearest(axis: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Index of the closest bin centre; values outside the axis go to its end."""
    return np.clip(np.rint((value - axis[0]) / (axis[1] - axis[0])), 0, len(axis) - 1).astype(int)


def augmented_response(drift: Drift, first: np.ndarray, second: np.ndarray, gamma0: np.ndarray, period_s: float,
                       dt_s: float, every: int = 1) -> np.ndarray:
    """Algorithm 1: Gamma(i, j, k), the response met k steps along the noiseless trajectory from bin (i, j).

    Kept only where it's negative and at least as good as the response at the start; 0 elsewhere. Empty bins count
    as 0 (section 3.4). Trajectories use Euler steps of `dt_s`, the controller's step, up to and including one period.
    `every` > 1 keeps only every so many steps, to save memory at small steps.
    """
    g0 = np.nan_to_num(np.asarray(gamma0, float), nan=0.0)
    steps = round(period_s / dt_s) + 1
    out = np.zeros((*g0.shape, (steps - 1) // every + 1), np.float32)
    x = np.stack(np.meshgrid(first, second, indexing="ij"), -1)
    for k in range(steps):
        if k % every == 0:
            g = g0[nearest(first, x[..., 0]), nearest(second, x[..., 1])]
            out[..., k // every] = np.where((g < 0) & (g <= g0), g, 0.0)
        x = x + dt_s * drift(x)
    return out


def oscillatory_power(x: np.ndarray, dt_s: float) -> float:
    """The paper's efficacy: the integral of the power spectral density of the signal, over all frequencies.

    One-sided periodogram of the whole record, mean removed (ours: we didn't find the paper's estimator or band), which makes
    it the signal's variance.
    """
    x = np.asarray(x, float)
    n = len(x)
    psd = 2.0 * dt_s / n * np.abs(np.fft.rfft(x - x.mean())) ** 2
    if n % 2 == 0:
        psd[-1] /= 2.0
    return float(psd.sum() / (n * dt_s))
