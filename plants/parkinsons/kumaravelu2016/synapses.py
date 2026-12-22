"""Synaptic kernels with transmission delays.

alpha (§2.1):   S(t) = gbar * ((t - ta)/tau) * exp(-(t - ta)/tau)
biexp (§2.3):   S(t) = gbar * f * (exp(-(t - ta)/tau_d) - exp(-(t - ta)/tau_r)), f normalises the peak
where ta = presynaptic spike time + td. The kernels are propagated exactly between time steps
(linear state equations), so their shape does not depend on dt.

Summation over spikes (the paper does not say): "sum", the default, adds every arrival (linear
superposition, as So, Kent & Grill 2012 did); "last" restarts the kernel at each arrival.
A KernelSet holds the kernel state of every (synapse type, presynaptic cell) pair of one kernel
family; the postsynaptic conductance is g * (W @ S) (Tables 2-10; summing over
inputs is our reading), assembled for all synapses at once in network.py.
"""
from __future__ import annotations

import math

import numpy as np


def biexp_peak_factor(tau_r: float, tau_d: float) -> float:
    """Peak normalisation of §2.3: f = 1 / (exp(-(tp-td)/tau_d) - exp(-(tp-td)/tau_r)),
    tp - td = tau_d*tau_r/(tau_d - tau_r) * ln(tau_d/tau_r)."""
    t_peak = tau_d * tau_r / (tau_d - tau_r) * math.log(tau_d / tau_r)
    return 1.0 / (math.exp(-t_peak / tau_d) - math.exp(-t_peak / tau_r))


def alpha_kernel(t: np.ndarray, gbar: float, tau: float) -> np.ndarray:
    """Alpha kernel (§2.1) for one spike arriving at t = 0 (zero before)."""
    t = np.asarray(t, dtype=float)
    return np.where(t >= 0, gbar * (t / tau) * np.exp(-np.maximum(t, 0) / tau), 0.0)


def biexp_kernel(t: np.ndarray, gbar: float, tau_r: float, tau_d: float) -> np.ndarray:
    """Bi-exponential kernel (§2.3) for one spike arriving at t = 0 (zero before)."""
    t = np.asarray(t, dtype=float)
    tp = np.maximum(t, 0)
    f = biexp_peak_factor(tau_r, tau_d)
    return np.where(t >= 0, gbar * f * (np.exp(-tp / tau_d) - np.exp(-tp / tau_r)), 0.0)


class KernelSet:
    """Every synapse type of one kernel family, column-stacked: state shape (n_networks, n_cols).

    Column c belongs to synapse type types[c // n_pre] and presynaptic cell c % n_pre.
    """

    def __init__(self, kind: str, specs: list[dict], n_pre: int, n_networks: int, dt: float, summation: str):
        self.kind = kind
        self.last = summation == "last"
        rep = lambda xs: np.repeat(np.asarray(xs, dtype=float), n_pre)
        if kind == "alpha":
            tau = rep([s["tau"] for s in specs])
            self.decay_x = np.exp(-dt / tau)
            self.ratio = dt / tau
            self.scale = rep([s["gbar"] for s in specs])
        elif kind == "biexp":
            self.decay_x = np.exp(-dt / rep([s["tau_d"] for s in specs]))
            self.decay_y = np.exp(-dt / rep([s["tau_r"] for s in specs]))
            self.scale = rep([s["gbar"] * biexp_peak_factor(s["tau_r"], s["tau_d"]) for s in specs])
        else:
            raise ValueError(f"unknown kernel {kind!r}")
        self.delay_steps = np.repeat([int(round(s["td"] / dt)) for s in specs], n_pre)
        self.shape = (n_networks, len(specs) * n_pre)
        self.reset()

    def reset(self) -> None:
        self.x = np.zeros(self.shape)  # alpha: (t/tau) e^{-t/tau};  biexp: e^{-t/tau_d}
        self.y = np.zeros(self.shape)  # alpha: e^{-t/tau};          biexp: e^{-t/tau_r}

    def value(self) -> np.ndarray:
        """S of every column (includes gbar, and f for biexp)."""
        if self.kind == "alpha":
            return self.scale * self.x
        return self.scale * (self.x - self.y)

    def advance(self, arrivals: np.ndarray) -> None:
        """Propagate exactly by dt, then add the spikes arriving now (bool, state shape)."""
        if self.kind == "alpha":
            self.x = self.decay_x * (self.x + self.ratio * self.y)
            self.y = self.decay_x * self.y
        else:
            self.x = self.decay_x * self.x
            self.y = self.decay_y * self.y
        if self.last:
            if arrivals.any():
                self.y = np.where(arrivals, 1.0, self.y)
                self.x = np.where(arrivals, 1.0 if self.kind == "biexp" else 0.0, self.x)
        else:
            self.y = self.y + arrivals
            if self.kind == "biexp":
                self.x = self.x + arrivals


class SpikeHistory:
    """Ring buffer of a population's spikes, long enough for its longest outgoing delay."""

    def __init__(self, max_delay_steps: int, shape: tuple[int, int]):
        self.length = max_delay_steps + 1
        self.shape = shape
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros((self.length,) + self.shape, dtype=bool)
        self.n = 0  # index of the newest entry written

    def push(self, spikes: np.ndarray) -> None:
        self.n += 1
        self.buf[self.n % self.length] = spikes

    def arrivals(self, delay_steps: int) -> np.ndarray:
        """Spikes emitted delay_steps ago (all False before the start)."""
        return self.buf[(self.n - delay_steps) % self.length]
