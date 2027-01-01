"""One population of phase oscillators whose coupling is weakened by vesicle depletion.

    d theta_i = (omega_i + k_t mean_j f(theta_j - theta_i) + I_t g(theta_i)) dt + zeta dW_i   Eq. 1
    I_t = I I_fact u(t), u = 1 for the one time step a pulse lasts                            Eq. 2
    dn/dt = (1 - n)/tau - sum_j delta(t - t_j) p I_fact n, for each of three vesicle pools    Eq. 4, 11
    k_t = k_mu max(M n) over the pools                                                        Eq. 5
    f(x) = f0 + f1 cos x + f2 sin x + f3 cos 2x + f4 sin 2x, g(x) = sin x                     Eq. 6

Eq. 1 adds up the pull of all N oscillators, and we divide that sum by N, which is our change (README.md says
why). `norm` picks the scaling: "mean" (the default) divides the sum over all N by N, "others" leaves j = i out
and divides by N - 1, and "sum" doesn't divide.

Euler-Maruyama with the paper's 0.1 ms step (§2.5). What our network does at rest depends on that step
(README.md). With a finer `dt_s` a pulse still lasts 0.1 ms, so the stimulation it delivers doesn't change.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .params import DT_S, Params

RECORDED = ("re_z", "abs_z", "abs_z2", "coupling", "dominant_fraction", "phase_rate")
NORMS = ("mean", "others", "sum")
PRCS = {"sine": 0, "constant": 1}     # constant: 1/sqrt(2) (S D.2)


@njit(cache=True, nogil=True)
def _run(theta, omega, pools, drive, release, rng, dt, k_mu, zeta, f, m, tau, p, norm, own, prc, every, out):
    """Advance `len(drive)` steps in place. `drive` is the stimulation term (rad/s) and `release` the
    factor on `p` at each step (0 = no pulse). One row of `out` per `every` steps, taken before the first of
    them; the last column is the mean phase advance over all of them, in Hz (Eq. S.2).

    The coupling term is `norm` (mean over all oscillators - `own`), so `own` takes out the j = i share."""
    n = len(theta)
    c, s = np.empty(n), np.empty(n)
    root = zeta * math.sqrt(dt)
    flat = 1.0 / math.sqrt(2.0)
    for k in range(len(drive)):
        c1 = s1 = c2 = s2 = 0.0
        for i in range(n):
            c[i], s[i] = math.cos(theta[i]), math.sin(theta[i])
            c1 += c[i]
            s1 += s[i]
            c2 += c[i] * c[i] - s[i] * s[i]
            s2 += 2.0 * s[i] * c[i]
        c1, s1, c2, s2 = c1 / n, s1 / n, c2 / n, s2 / n
        level = 0.0
        for q in range(len(pools)):
            level = max(level, m[q] * pools[q])
        if k % every == 0:
            near = 0
            for i in range(n):
                near += c[i] * c1 + s[i] * s1 > 0
            row = k // every
            out[row, 0] = c1
            out[row, 1] = math.hypot(c1, s1)
            out[row, 2] = math.hypot(c2, s2)
            out[row, 3] = level
            out[row, 4] = near / n
            out[row, 5] = 0.0
        gain = k_mu * level * norm
        advance = 0.0
        for i in range(n):
            ci, si = c[i], s[i]
            ci2, si2 = ci * ci - si * si, 2.0 * si * ci
            # mean_j cos(theta_j - theta_i) and mean_j sin(theta_j - theta_i), first and second harmonic
            fsum = (f[0] + f[1] * (c1 * ci + s1 * si) + f[2] * (s1 * ci - c1 * si)
                    + f[3] * (c2 * ci2 + s2 * si2) + f[4] * (s2 * ci2 - c2 * si2))
            g = si if prc == 0 else flat
            new = theta[i] + (omega[i] + gain * (fsum - own) + drive[k] * g) * dt + root * rng.standard_normal()
            advance += new - theta[i]
            theta[i] = new % (2.0 * math.pi)
        out[k // every, 5] += advance / (n * 2.0 * math.pi * dt * every)
        for q in range(len(pools)):
            pools[q] += (1.0 - pools[q]) * dt / tau[q] - release[k] * p[q] * pools[q]


class Network:
    """The population's state, advanced in blocks of steps.

    Start: every pool full (§2.7), phases uniform on the circle (ours), natural
    frequencies drawn from N(omega, sigma^2) (§2.4). `depletion=False` holds the pools full (S C.2).
    """

    def __init__(self, params: Params, seed: int, *, dt_s: float = DT_S, norm: str = "mean",
                 prc: str = "sine", depletion: bool = True):
        if norm not in NORMS:
            raise ValueError(f"norm is one of {NORMS}")
        if norm == "others" and params.n < 2:
            raise ValueError("norm 'others' needs at least two oscillators")
        if prc not in PRCS:
            raise ValueError(f"prc is one of {sorted(PRCS)}")
        ratio = DT_S / dt_s
        if ratio < 1 - 1e-9 or abs(ratio - round(ratio)) > 1e-9:
            raise ValueError("dt_s must divide the paper's 0.1 ms step")
        self.params, self.dt, self.per_pulse = params, dt_s, round(ratio)
        self.norm, self.prc, self.depletion = norm, PRCS[prc], depletion
        self.rng = np.random.default_rng(seed)
        self.theta = self.rng.uniform(0.0, 2 * np.pi, params.n)
        self.omega = 2 * np.pi * self.rng.normal(params.omega_hz, params.sigma_hz, params.n)
        self.pools = np.ones(len(params.p))

    def run(self, pulse: np.ndarray, release: np.ndarray | None = None) -> np.ndarray:
        """One entry of `pulse` per 0.1 ms: the intensity relative to the fitted one (`I_fact`, 0 = none).

        `release` is the factor on the release probabilities, `pulse` itself unless given. Returns one
        row of `RECORDED` per entry, each taken at the start of its 0.1 ms.
        """
        q, r = self.params, self.per_pulse
        pulse = np.asarray(pulse, dtype=float)
        release = pulse if release is None else np.asarray(release, dtype=float)
        fine = np.zeros(len(pulse) * r)
        if self.depletion:
            fine[::r] = release
        out = np.empty((len(pulse), len(RECORDED)))
        norm = {"mean": 1.0, "others": q.n / max(q.n - 1, 1), "sum": float(q.n)}[self.norm]
        own = (q.f[0] + q.f[1] + q.f[3]) / q.n if self.norm == "others" else 0.0     # f(0) / N
        _run(self.theta, self.omega, self.pools, np.repeat(pulse * q.stim_i, r), fine, self.rng, self.dt,
             q.k_mu, q.zeta, np.array(q.f), np.array(q.m), np.array(q.tau_s), np.array(q.p),
             norm, own, self.prc, r, out)
        return out


def pulse_steps(start: int, n: int, frequency_hz: float) -> np.ndarray:
    """Which of the steps `start .. start + n - 1` (0.1 ms each, counted from the train's onset) carry a
    pulse: those with t mod 1/f_stim < 0.1 ms (Eq. 2). Returned as offsets from `start`."""
    period = 1.0 / (frequency_hz * DT_S)
    first = math.ceil(start / period - 1e-9)
    last = math.ceil((start + n) / period - 1e-9)
    return np.ceil(np.arange(first, last) * period - 1e-9).astype(int) - start


def pool_occupancy(params: Params, frequency_hz: float) -> np.ndarray:
    """Each pool's occupancy under endless stimulation, averaging the pulses into a rate (Eq. 4)."""
    return 1.0 / (1.0 + np.array(params.p) * frequency_hz * np.array(params.tau_s))
