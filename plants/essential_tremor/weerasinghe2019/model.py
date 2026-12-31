"""The full population: N phase oscillators, all coupled to all, stepped with Euler (Eq. 12-13).

    d theta_l / dt = omega_l + k rho sin(psi - theta_l) + I X(t) Z(theta_l)

`k` may be an array: one independent population per entry, stepped together. A pulse is one time step with
X = 1. `noise` adds sigma sqrt(dt) N(0, 1) to each step (S1 Appendix, Eq. 15); the main text has none.
"""
from __future__ import annotations

import numpy as np

from .params import DT_S, GAMMA, N, OMEGA0
from .response import Fourier

TWO_PI = 2 * np.pi


class Kuramoto:
    def __init__(self, k, *, n: int = N, omega0=OMEGA0, gamma=GAMMA, dt: float = DT_S, frequencies: str = "random",
                 noise=0.0, start: str = "synchronized", seed: int = 0):
        self.k = np.atleast_1d(np.asarray(k, float))
        self.n, self.dt = int(n), float(dt)
        self.rng = np.random.default_rng(seed)
        shape = (len(self.k), self.n)
        omega0, gamma, noise = (np.broadcast_to(np.asarray(v, float), len(self.k))[:, None] for v in (omega0, gamma, noise))
        if frequencies == "random":            # independent Cauchy draws, as g(omega) asks
            spread = self.rng.standard_cauchy(shape)
        elif frequencies == "quantile":        # evenly spaced quantiles of the same Cauchy, shuffled
            q = np.tan(np.pi * ((np.arange(self.n) + 0.5) / self.n - 0.5))
            spread = np.stack([self.rng.permutation(q) for _ in self.k])
        elif frequencies == "normal":          # S1 Appendix only
            spread = self.rng.standard_normal(shape)
        else:
            raise ValueError("frequencies is 'random', 'quantile' or 'normal'")
        if start not in ("synchronized", "random"):
            raise ValueError("start is 'synchronized' or 'random'")
        self.omega = omega0 + gamma * spread
        self.noise = noise * np.sqrt(self.dt) if np.any(noise) else None
        self.theta = np.zeros(shape) if start == "synchronized" else self.rng.uniform(0, TWO_PI, shape)

    @property
    def order(self) -> np.ndarray:
        """r for each population (Eq. 6)."""
        return np.cos(self.theta).mean(-1) + 1j * np.sin(self.theta).mean(-1)      # as in `step`, to the last digit

    def step(self, intensity: float = 0.0, z: Fourier | None = None) -> np.ndarray:
        """One Euler step, with X = 1 if `intensity` isn't zero. Returns r before the step."""
        s, c = np.sin(self.theta), np.cos(self.theta)
        x, y = c.mean(-1), s.mean(-1)
        rate = self.omega + self.k[:, None] * (y[:, None] * c - x[:, None] * s)
        if intensity:
            rate += intensity * z(self.theta)
        self.theta += self.dt * rate
        if self.noise is not None:
            self.theta += self.noise * self.rng.standard_normal(self.theta.shape)
        np.mod(self.theta, TWO_PI, out=self.theta)
        return x + 1j * y

    def settle(self, seconds: float) -> None:
        for _ in range(round(seconds / self.dt)):
            self.step()


def snapshots(net: Kuramoto, phases: np.ndarray, max_steps: int = 5000) -> np.ndarray:
    """Every population's state as its phase psi passes each of `phases` (rad): (population, phase, oscillator)."""
    phases = np.mod(np.asarray(phases, float), TWO_PI)
    out = np.empty((len(net.k), len(phases), net.n))
    todo = np.ones(out.shape[:2], bool)
    before = np.angle(net.order)
    for _ in range(max_steps):
        net.step()
        now = np.angle(net.order)
        moved = np.mod(now - before + np.pi, TWO_PI) - np.pi
        since = np.mod(now[:, None] - phases, TWO_PI)               # how far past each phase we are
        hit = todo & (moved[:, None] > 0) & (since < moved[:, None])
        for p, j in zip(*np.nonzero(hit)):
            out[p, j] = net.theta[p]
        todo &= ~hit
        before = now
        if not todo.any():
            return out
    raise RuntimeError(f"psi didn't pass {int(todo.sum())} of the asked phases in {max_steps} steps")


def pulse_response(theta: np.ndarray, z: Fourier, intensity: float, dt: float = DT_S,
                   fraction: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """What one pulse does to each state in `theta`, over the step it lasts.

    Returns (rho, psi) before the pulse and the changes in rho and psi it causes, divided by dt. The natural
    motion over the step isn't in the difference: with its fast, wide-tailed frequencies it would swamp the
    pulse. `fraction` stimulates only the first share of the oscillators, whose
    frequencies are drawn independently, so any share is a random one (Fig. 14).
    """
    kick = dt * intensity * z(theta)
    kick[..., round(fraction * theta.shape[-1]):] = 0.0
    before = np.exp(1j * theta).mean(-1)
    # exp(i kick) - 1 without cancellation, so tiny pulses keep their digits
    change = (np.exp(1j * theta) * np.expm1(1j * kick)).mean(-1)
    after = before + change
    rho = np.abs(before)
    d_rho = (2 * (np.conj(before) * change).real + np.abs(change) ** 2) / (np.abs(after) + rho)
    return rho, np.mod(np.angle(before), TWO_PI), d_rho / dt, np.angle(after / before) / dt
