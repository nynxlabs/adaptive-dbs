"""Eqs. 1-6: two circuits of cortex, striatum, STN, GPi and thalamus, joined by STN -> GPi of the other circuit.

    tau dm/dt = -m + A,   A = [I - T]+,   I = sum of G/K J m(t - delay) + H + noise

Each connection carries G/K, so the summed weight is G, as in the steady states of Eqs. 26-28. One class covers both models: `n = 1`
with no noise is the reduced one. The full network's synapses are in single precision, the reduced model in double.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .params import D_MVT, D_STR, DT, GAIN, POPULATIONS, PROJECTIONS, Params

CTX, STR, STN, GPI, TH = range(5)
_ENDS = {"ctx_th": (CTX, TH), "str_ctx": (STR, CTX), "stn_ctx": (STN, CTX), "gpi_stn": (GPI, STN), "gpi_str": (GPI, STR), "th_gpi": (TH, GPI)}
_SIGN = {"gpi_str": -1.0, "th_gpi": -1.0}
_SAMPLE = 20  # units in the paper's population activities


class Network:
    """State of one network. The seed draws connections and thresholds, then the noise. Everything starts at rest (m = 0)."""

    def __init__(self, params: Params, seed=0, dt: float = DT):
        self.params, self.dt = params, dt
        wiring, noise = np.random.SeedSequence(seed).spawn(2)
        rng, self._rng = np.random.default_rng(wiring), np.random.default_rng(noise)
        p, n = params, params.n
        self._lag = {}
        for name in PROJECTIONS:
            steps = round(p.delays[name] / dt)
            if steps < 0 or abs(steps * dt - p.delays[name]) > 1e-9:
                raise ValueError(f"delay {name} is not a whole number of {dt} ms steps")
            self._lag[name] = steps
        self.links = {q: [self._wire(rng, q) for _ in range(2)] for q in PROJECTIONS}
        self.cross = [self._wire(rng, "gpi_stn", p.gamma) for _ in range(2)]  # [k]: into circuit k from the other one
        self.threshold = np.empty((5, 2, n), np.float32)
        for i, pop in enumerate(POPULATIONS):
            self.threshold[i] = p.threshold[pop]
        if p.str_threshold_sd:
            self.threshold[STR] += rng.normal(0.0, p.str_threshold_sd, (2, n))
        scale = 1.0 if p.noise == "per_step" else (1.0 / dt) ** 0.5
        self._sigma = np.array([p.sigma[q] * scale for q in POPULATIONS], np.float32)[:, None, None]
        self._tau = np.array([p.tau * (p.mu if q == "stn_ctx" else 1.0) for q in PROJECTIONS], np.float32)
        self.sample = np.array([[rng.choice(n, min(_SAMPLE, n), replace=False) for _ in range(2)] for _ in POPULATIONS])
        self._depth = max(self._lag.values()) + 1
        dtype = np.float64 if n == 1 else np.float32
        self._m = np.zeros((self._depth, len(PROJECTIONS), 2, n), dtype)  # ring of past synaptic outputs
        self.threshold = self.threshold.astype(dtype) if n > 1 else np.array([[[p.threshold[q]]] * 2 for q in POPULATIONS], dtype)
        self.steps = 0

    def _wire(self, rng, name: str, factor: float = 1.0):
        p = self.params
        w = _SIGN.get(name, 1.0) * factor * p.g[name] / p.k[name]
        if p.n == 1:
            return np.array([[w]])
        on = rng.random((p.n, p.n)) < p.k[name] / p.n
        return sparse.csr_matrix(on, dtype=np.float32) * np.float32(w) if p.k[name] < 0.2 * p.n else on.astype(np.float32) * np.float32(w)

    def advance(self, steps: int, ctx=0.0, striatum=0.0, stn=0.0) -> Run:
        """Euler steps. Inputs, in model units: a number, or an array per step, or per step and circuit."""
        n, dt = self.params.n, self.dt
        h = {i: np.broadcast_to(v if (v := np.asarray(x, float)).ndim != 1 else v[:, None], (steps, 2)) for i, x in ((CTX, ctx), (STR, striatum), (STN, stn))}
        full, part = np.empty((steps, 5, 2)), np.empty((steps, 5, 2))
        total = np.zeros((5, 2, n))
        rate = (dt / self._tau)[:, None, None].astype(self._m.dtype)
        rows = np.arange(5)[:, None, None], np.arange(2)[None, :, None]
        for s in range(steps):
            now = self.steps % self._depth
            drive = np.zeros((5, 2, n), self._m.dtype)
            for q, name in enumerate(PROJECTIONS):
                past = self._m[(self.steps - self._lag[name]) % self._depth, q]
                target = _ENDS[name][0]
                for k in range(2):
                    drive[target, k] += self.links[name][k] @ past[k]
                    if name == "gpi_stn":
                        drive[target, k] += self.cross[k] @ past[1 - k]
            for i, x in h.items():
                drive[i] += x[s][:, None].astype(drive.dtype)
            if self._sigma.any():
                drive += self._sigma * self._rng.standard_normal(drive.shape, np.float32)
            a = GAIN * np.maximum(drive - self.threshold, 0.0)
            source = np.stack([a[_ENDS[q][1]] for q in PROJECTIONS])
            self._m[(self.steps + 1) % self._depth] = self._m[now] + rate * (source - self._m[now])
            full[s], part[s] = a.mean(axis=2), a[rows[0], rows[1], self.sample].mean(axis=2)
            total += a
            self.steps += 1
        return Run(full, part, total / max(steps, 1), dt)


class Run:
    """Activities in model units, [step, population, circuit]: `full` over all neurons, `sample` over the paper's 20 units.
    `per_neuron` [population, circuit, neuron] is the mean over the run."""

    def __init__(self, full, sample, per_neuron, dt):
        self.full, self.sample, self.per_neuron, self.dt = full, sample, per_neuron, dt


def movement_input(steps: int, onset: float, height: float, dt: float = DT, duration: float = D_MVT) -> np.ndarray:
    """Eq. 7: a cos^2 bump that starts at `onset` ms and lasts `duration`."""
    t = np.arange(steps) * dt - onset
    return np.where((t > 0) & (t < duration), height * np.cos(np.pi * (t - duration / 2) / duration) ** 2, 0.0)


def striatal_input(steps: int, onset: float, height: float, dt: float = DT, duration: float = D_STR) -> np.ndarray:
    """Eq. 9: +height in circuit 1, -height in circuit 2."""
    t = np.arange(steps) * dt - onset
    on = ((t > 0) & (t < duration)) * height
    return np.stack([on, -on], axis=1)
