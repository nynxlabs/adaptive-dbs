"""The two neurons of Wilson & Moehlis (2015): their cycles, their response curves f and Z, and noisy populations.

A spike is V rising through SPIKE_MV after having been below REARM_MV since the last one, so a pulse that lifts V during the
downstroke isn't counted. Phase 0 is the spike. Time in ms, V in mV, noise strength eps in mV/sqrt(ms).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from . import params as p
from .params import Neuron
from .phase import Curve, curve_from_samples

SPIKE_MV, REARM_MV = -20.0, -50.0
DT = 0.01  # ms, single neurons (RK4)
DT_POPULATION = 0.02  # ms, noisy populations (Heun)
p_alpha, p_VT, p_sT, p_beta, p_VG = (p.SYN[k] for k in ("alpha2", "V_T", "sigma_T", "beta2", "V_G"))


@njit(cache=True)
def _lin(x):
    """x / (1 - exp(-x)), 1 at x = 0."""
    return 1.0 + 0.5 * x if abs(x) < 1e-6 else x / (1.0 - np.exp(-x))


@njit(cache=True)
def rhs(kind, scale, V, a, b, I):
    """dV/dt and the gates' derivatives. Thalamic: a = h, b = r. Hodgkin-Huxley: a = n, b unused."""
    if kind == 0:
        m = 1.0 / (1.0 + np.exp(-(V + 37.0) / 7.0))
        q = 1.0 / (1.0 + np.exp(-(V + 60.0) / 6.2))
        k = 0.75 * (1.0 - a)
        dV = (I - p.TC_G_L * (V - p.TC_E_L) - p.TC_G_NA * m * m * m * a * (V - p.TC_E_NA)
              - p.TC_G_K * k * k * k * k * (V - p.TC_E_K) - p.TC_G_T * q * q * b * (V - p.TC_E_T))
        h_inf = 1.0 / (1.0 + np.exp((V + 41.0) / 4.0))
        rate_h = 0.128 * np.exp(-(V + 46.0) / 18.0) + 4.0 / (1.0 + np.exp(-(V + 23.0) / 5.0))
        r_inf = 1.0 / (1.0 + np.exp((V + 84.0) / 4.0))
        tau_r = scale * (28.0 + np.exp(-(V + 25.0) / 10.5))
        return dV, (h_inf - a) * rate_h, (r_inf - b) / tau_r
    am = _lin((V + 40.0) / 10.0)
    bm = 4.0 * np.exp(-(V + 65.0) / 18.0)
    m = am / (am + bm)
    dV = I - p.G_NA * m * m * m * (0.8 - a) * (V - p.V_NA) - p.G_K * a * a * a * a * (V - p.V_K) - p.G_L * (V - p.V_L)
    return dV, 0.1 * _lin((V + 55.0) / 10.0) * (1.0 - a) - 0.125 * np.exp(-(V + 65.0) / 80.0) * a, 0.0


@njit(cache=True)
def _rk4(kind, scale, V, a, b, I, dt):
    k1 = rhs(kind, scale, V, a, b, I)
    k2 = rhs(kind, scale, V + 0.5 * dt * k1[0], a + 0.5 * dt * k1[1], b + 0.5 * dt * k1[2], I)
    k3 = rhs(kind, scale, V + 0.5 * dt * k2[0], a + 0.5 * dt * k2[1], b + 0.5 * dt * k2[2], I)
    k4 = rhs(kind, scale, V + dt * k3[0], a + dt * k3[1], b + dt * k3[2], I)
    return (V + dt / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            a + dt / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
            b + dt / 6.0 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]))


@njit(cache=True)
def _spike_time(kind, scale, I_b, V, a, b, armed, u, dt, count, t_max):
    """Time of the count-th spike from this state, the current u[k] added during step k; and the state there. nan if none by t_max."""
    seen = 0
    for k in range(int(t_max / dt)):
        I = I_b + (u[k] if k < len(u) else 0.0)
        V1, a1, b1 = _rk4(kind, scale, V, a, b, I, dt)
        if armed and V1 >= SPIKE_MV:
            armed = False
            seen += 1
            if seen == count:
                lo, hi = 0.0, dt  # the fraction of this step at which V crosses, by bisection on the step itself
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    if _rk4(kind, scale, V, a, b, I, mid)[0] >= SPIKE_MV:
                        hi = mid
                    else:
                        lo = mid
                V, a, b = _rk4(kind, scale, V, a, b, I, hi)
                return k * dt + hi, V, a, b
        elif not armed and V1 < REARM_MV:
            armed = True
        V, a, b = V1, a1, b1
    return np.nan, V, a, b


@njit(cache=True)
def _along(kind, scale, I_b, V, a, b, T, n, sub):
    """States at phases j/n of the cycle that starts at a spike, and whether the neuron is ready to spike again."""
    y, ready = np.empty((n, 3)), np.zeros(n, np.bool_)
    armed = False
    for j in range(n):
        y[j, 0], y[j, 1], y[j, 2], ready[j] = V, a, b, armed
        for _ in range(sub):
            V, a, b = _rk4(kind, scale, V, a, b, I_b, T / (n * sub))
            if V < REARM_MV:
                armed = True
    return y, ready


@njit(cache=True, parallel=True)
def _spike_times(kind, scale, I_b, y, ready, u, dt, count, t_max):
    t = np.empty(len(y))
    for j in prange(len(y)):
        t[j] = _spike_time(kind, scale, I_b, y[j, 0], y[j, 1], y[j, 2], ready[j], u, dt, count, t_max)[0]
    return t


_NO_INPUT = np.zeros(0)


@dataclass(frozen=True)
class Cycle:
    neuron: Neuron
    T: float  # period, ms
    start: tuple[float, float, float]  # the state at the spike

    @property
    def rate_hz(self) -> float:
        return 1000.0 / self.T

    def states(self, n: int, dt: float = DT):
        return _along(self.neuron.kind, self.neuron.tau_r_scale, self.neuron.I_b, *self.start, self.T, n,
                      int(np.ceil(self.T / (n * dt))))


def cycle(neuron: Neuron, *, settle_ms: float = 3000.0, dt: float = DT) -> Cycle:
    """The neuron's periodic firing without input or noise. Raises if it isn't firing after `settle_ms`."""
    c = (neuron.kind, neuron.tau_r_scale, neuron.I_b)
    y = (-60.0, 0.4, 0.05)
    n = int(settle_ms / dt)
    y = _advance(*c, *y, n, dt)
    t, *y = _spike_time(*c, *y, y[0] < REARM_MV, _NO_INPUT, dt, 2, 2000.0)
    if np.isnan(t):
        raise ValueError(f"the neuron doesn't fire at I_b = {neuron.I_b}")
    t, *_ = _spike_time(*c, *y, False, _NO_INPUT, dt, 20, 20_000.0)
    return Cycle(neuron, t / 20.0, tuple(y))


@njit(cache=True)
def _advance(kind, scale, I_b, V, a, b, n, dt):
    for _ in range(n):
        V, a, b = _rk4(kind, scale, V, a, b, I_b, dt)
    return V, a, b


def pulse_samples(cyc: Cycle, S: float, n: int = 1000, *, spikes: int = 1, dt: float = DT) -> np.ndarray:
    """f at phases j/n by the direct method (after Eq. 2): start a pulse of strength S at a known phase and time the next
    spike. Positive is an advance, in cycles. `spikes` > 1 times a later spike instead, once the cell is back on its cycle."""
    y, ready = cyc.states(n, dt)
    q = cyc.neuron
    t = _spike_times(q.kind, q.tau_r_scale, q.I_b, y, ready, p.pulse(q.kind, S, dt), dt, spikes, (spikes + 3) * cyc.T)
    if np.isnan(t).any():
        raise ValueError(f"no spike after a pulse of {S}")
    f = spikes - np.arange(n) / n - t / cyc.T
    if spikes > 1:  # a pulse that adds a spike shifts f by a whole cycle, which the map doesn't see
        f = np.unwrap(f, period=1.0)
        f -= np.round(np.median(f))
        if abs(f[-1] - f[0]) > 0.5:
            raise ValueError(f"a pulse of {S} resets the phase (winding number 0): f isn't periodic")
    return f


def pulse_curve(cyc: Cycle, S: float, n: int = 1000, **kw) -> Curve:
    """f as a curve. A pulse just before a spike hardly moves that spike, one just after it moves the next, so timing the next
    spike leaves a small step in f at phase 0; the monotone interpolant doesn't ring there."""
    return curve_from_samples(np.arange(n) / n, pulse_samples(cyc, S, n, **kw), monotone=True)


def noise_curve(cyc: Cycle, n: int = 250, *, step_mv: float = 0.01, spikes: int = 15, dt: float = DT) -> Curve:
    """Z (cycles/mV): the lasting phase shift from a small step in V, both ways, per mV. The same function the adjoint
    equation gives; C = 1, so a step in V is a charge."""
    y, ready = cyc.states(n, dt)
    q = cyc.neuron
    t = []
    for sign in (1.0, -1.0):
        z = y.copy()
        z[:, 0] += sign * step_mv
        t.append(_spike_times(q.kind, q.tau_r_scale, q.I_b, z, ready, _NO_INPUT, dt, spikes, (spikes + 3) * cyc.T))
    d = (t[1] - t[0]) / cyc.T
    d -= np.round(d)  # at the spike itself a step decides which spike is the first one counted
    return curve_from_samples(np.arange(n) / n, d / (2.0 * step_mv))


# ---------------------------------------------------------------- populations


@njit(cache=True, parallel=True)
def _run_alone(kind, scale, I_b, y0, ready0, u, eps, dt, snaps, seeds):
    N, amp = len(y0), eps * np.sqrt(dt)
    out, ready = np.empty((len(snaps), N, 3)), np.empty((len(snaps), N), np.bool_)
    spikes = np.zeros(N, np.int64)
    for i in prange(N):
        np.random.seed(seeds[i])  # each neuron its own stream, so the number of threads changes nothing
        V, a, b, armed, s = y0[i, 0], y0[i, 1], y0[i, 2], ready0[i], 0
        for k in range(snaps[-1] + 1):
            if k == snaps[s]:
                out[s, i, 0], out[s, i, 1], out[s, i, 2], ready[s, i] = V, a, b, armed
                s += 1
                if s == len(snaps):
                    break
            I, dW = I_b + u[k], amp * np.random.standard_normal()
            d = rhs(kind, scale, V, a, b, I)
            e = rhs(kind, scale, V + dt * d[0] + dW, a + dt * d[1], b + dt * d[2], I)
            V += 0.5 * dt * (d[0] + e[0]) + dW
            a += 0.5 * dt * (d[1] + e[1])
            b += 0.5 * dt * (d[2] + e[2])
            if armed and V >= SPIKE_MV:
                armed = False
                spikes[i] += 1
            elif not armed and V < REARM_MV:
                armed = True
    return out, ready, spikes


@njit(cache=True)
def _ds(V, s):
    return p_alpha * (1.0 - s) / (1.0 + np.exp(-(V - p_VT) / p_sT)) - p_beta * s


@njit(cache=True)
def _run_coupled(kind, scale, I_b, y0, ready0, u, eps, dt, snaps, seed, K):
    """As `_run_alone`, plus K mean(s) (V - V_G) for every neuron (Eq. 9; K < 0 flips its sign). All neurons step together."""
    N, amp = len(y0), eps * np.sqrt(dt)
    np.random.seed(seed)
    out, ready = np.empty((len(snaps), N, 3)), np.empty((len(snaps), N), np.bool_)
    spikes = np.zeros(N, np.int64)
    y, armed, syn = y0.copy(), ready0.copy(), np.zeros(N)
    d, e, dW, ds = np.empty((N, 3)), np.empty((N, 3)), np.empty(N), np.empty(N)
    s = 0
    for k in range(snaps[-1] + 1):
        if k == snaps[s]:
            out[s], ready[s] = y, armed
            s += 1
            if s == len(snaps):
                break
        g, I = K * syn.mean(), I_b + u[k]
        total = 0.0
        for i in range(N):
            dW[i] = amp * np.random.standard_normal()
            d[i, 0], d[i, 1], d[i, 2] = rhs(kind, scale, y[i, 0], y[i, 1], y[i, 2], I + g * (y[i, 0] - p_VG))
            ds[i] = _ds(y[i, 0], syn[i])
            total += syn[i] + dt * ds[i]
        g = K * total / N
        for i in range(N):
            V = y[i, 0] + dt * d[i, 0] + dW[i]
            e0, e1, e2 = rhs(kind, scale, V, y[i, 1] + dt * d[i, 1], y[i, 2] + dt * d[i, 2], I + g * (V - p_VG))
            syn[i] += 0.5 * dt * (ds[i] + _ds(V, syn[i] + dt * ds[i]))
            y[i, 0] += 0.5 * dt * (d[i, 0] + e0) + dW[i]
            y[i, 1] += 0.5 * dt * (d[i, 1] + e1)
            y[i, 2] += 0.5 * dt * (d[i, 2] + e2)
            if armed[i] and y[i, 0] >= SPIKE_MV:
                armed[i] = False
                spikes[i] += 1
            elif not armed[i] and y[i, 0] < REARM_MV:
                armed[i] = True
    return out, ready, spikes


def pulse_train(kind: int, S: float, hz: float, first_ms: float, total_ms: float, dt: float = DT):
    """(current per step, start times) of pulses every 1/hz. A pulse edge inside a step gives that step its share of charge."""
    starts = np.arange(first_ms, total_ms - 1.0, 1000.0 / hz)
    shape, n = p.pulse(kind, S, dt), round(total_ms / dt)
    at = starts / dt
    k = np.floor(at + 1e-9).astype(int)
    part = np.clip(at - k, 0.0, 1.0)[:, None]
    u = np.zeros(n + len(shape) + 1)
    j = k[:, None] + np.arange(len(shape))
    np.add.at(u, j, (1.0 - part) * shape)
    np.add.at(u, j + 1, part * shape)
    return u[:n], starts


@dataclass(frozen=True)
class Snapshots:
    phases: np.ndarray  # (snapshots, neurons), cycles; nan where a neuron had no next spike
    rate_hz: float  # mean firing rate over the whole run


def population(cyc: Cycle, S: float, hz: float, eps: float, *, N: int, total_ms: float, every: int, snapshots: int, seed: int,
               first_ms: float | None = None, sine: float = 0.0, K: float = 0.0, start: str = "uniform", dt: float = DT_POPULATION) -> Snapshots:
    """N noisy neurons under pulses (Eqs. 1, 9, 10); their phases just before each of the last `snapshots` x `every`-th pulses.

    sine: amplitude of an added sin(2 pi t/T) at the neuron's own rate. K: synaptic strength, sign as in Eq. 9.
    start: "uniform" (random phases) or "sync" (all at phase 0), on the cycle.
    """
    q = cyc.neuron
    rng = np.random.default_rng(seed)
    theta = rng.random(N) if start == "uniform" else np.zeros(N)
    fine, ready = cyc.states(4000)
    j = np.floor(theta * 4000).astype(int)
    u, starts = pulse_train(q.kind, S, hz, 1000.0 / hz if first_ms is None else first_ms, total_ms, dt)
    if sine:
        u = u + sine * np.sin(2.0 * np.pi * (np.arange(len(u)) + 0.5) * dt / cyc.T)
    picked = starts[::-1][: every * snapshots : every][::-1]
    if len(picked) < snapshots:
        raise ValueError("the run is too short for that many snapshots")
    snaps = np.floor(picked / dt + 1e-9).astype(np.int64)
    c = (q.kind, q.tau_r_scale, q.I_b, fine[j], ready[j], u, eps, dt, snaps)
    if K:
        y, armed, n = _run_coupled(*c, int(rng.integers(2**31)), K)
    else:
        y, armed, n = _run_alone(*c, rng.integers(2**31, size=N))
    return Snapshots(phase_of(cyc, y.reshape(-1, 3), armed.ravel()).reshape(snapshots, N), n.mean() / (snaps[-1] * dt) * 1000.0)


def phase_of(cyc: Cycle, y: np.ndarray, ready: np.ndarray, dt: float = DT) -> np.ndarray:
    """Phase of any state: let the neuron run on without noise, pulses or synapses and time its next spike, as the direct method does."""
    q = cyc.neuron
    return np.mod(1.0 - _spike_times(q.kind, q.tau_r_scale, q.I_b, y, ready, _NO_INPUT, dt, 1, 5 * cyc.T) / cyc.T, 1.0)
