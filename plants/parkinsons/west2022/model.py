"""The West et al. 2022 neural mass model: nine populations, second-order, delayed, stochastic.

For population i (Eq. S1.4-S1.17; time in s, gains in Hz):

    dv_i = x_i dt
    dx_i = [ (1/tau_i) (sum_j H_ij S_i(v_j) + A^n(t) + u_i) - (2/tau_i) x_i - v_i / tau_i^2 ] dt
    A^n(t) = sum_m omega_nm S_n(V^m(t - D_nm)),   S_i(v) = 1 / (1 + exp(-R_i v))

The slope belongs to the receiving population. Euler-Maruyama
(S2 Appendix): u_i = C_i W, W ~ N(0, sigma), and the noise increment is sqrt(h) C_i sigma xi / tau_i.
All increments use the state at the start of the step.

We didn't find `R` or `sigma` in the paper, so they are required. Our other choices are keywords, and the
defaults are what our runs use:

- `sigmoid`: "printed" (Eq. 2), or "centred" (minus 1/2);
- `noise`: which cortical layers get noise: "table" (mp and dp), "equations" (sp and dp) or "middle"
  (mp only). The other five populations always get it;
- `stim_scaling`: "as_noise" (times sqrt(h), like the noise, so its effect depends on the step) or
  "drift" (an ordinary input, times h).
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from .params import INPUT_POP, POPULATIONS, SOURCE_POP, SOURCES, STEP_MS, Arrays, arrays

NOISE_LAYERS = {"table": (0, 3), "equations": (1, 3), "middle": (0,)}


@nb.njit(cache=True)
def _advance(v, x, ring, pos, out, xi, every, h, tau, tgt_l, src_l, g_l, tgt_n, src_n, g_n, lag, pop_n,
             slope, offset, noise_inc, spop, stim_inc, stim_w, phase, src_pop):
    n_ring = ring.shape[0]
    drive = np.empty(9)
    for k in range(xi.shape[0]):
        for i in range(9):
            drive[i] = 0.0
        for e in range(g_l.size):
            i = tgt_l[e]
            drive[i] += g_l[e] * (1.0 / (1.0 + math.exp(-slope[i] * v[src_l[e]])) - offset)
        for e in range(g_n.size):
            i = pop_n[e]
            past = ring[(pos - lag[e]) % n_ring, src_n[e]]
            drive[i] += g_n[e] * (1.0 / (1.0 + math.exp(-slope[i] * past)) - offset)
        stim = stim_inc * math.sin(phase + stim_w * k) if stim_inc != 0.0 else 0.0
        for i in range(9):
            dx = h * (drive[i] / tau[i] - 2.0 * x[i] / tau[i] - v[i] / (tau[i] * tau[i])) + noise_inc[i] * xi[k, i]
            if i == spop:
                dx += stim
            v[i] += h * x[i]
            x[i] += dx
        pos = (pos + 1) % n_ring
        for s in range(6):
            ring[pos, s] = v[src_pop[s]]
        if (k + 1) % every == 0:
            for i in range(9):
                out[(k + 1) // every - 1, i] = v[i]
    return pos


class CBGT:
    """One copy of the circuit. `run(n)` returns `n` output samples of all nine voltages.

    The noise depends only on the seed and the number of steps taken, never on the stimulation, so a
    stimulated run can repeat a baseline's noise, as in the paper.
    """

    def __init__(self, *, R, sigma: float, seed: int, scale=None, h_ms: float = STEP_MS, out_ms: float = 1.0,
                 column: str = "posterior", sigmoid: str = "printed", noise: str = "table",
                 stim_site: str = "sp", stim_scaling: str = "as_noise"):
        self.slope = np.broadcast_to(np.asarray(R, float), (9,)).copy()
        if not (np.all(np.isfinite(self.slope)) and np.all(self.slope > 0)):
            raise ValueError("R must be positive: one slope, or one per population")
        if not (math.isfinite(sigma) and sigma >= 0):
            raise ValueError("sigma must be a number >= 0")
        if sigmoid not in ("printed", "centred"):
            raise ValueError("sigmoid is 'printed' or 'centred'")
        if noise not in NOISE_LAYERS:
            raise ValueError(f"noise is one of {sorted(NOISE_LAYERS)}")
        if stim_scaling not in ("as_noise", "drift"):
            raise ValueError("stim_scaling is 'as_noise' or 'drift'")
        self.every = round(out_ms / h_ms)
        if self.every < 1 or not math.isclose(self.every * h_ms, out_ms, rel_tol=1e-9):
            raise ValueError("out_ms must be a whole number of h_ms")
        self.p: Arrays = arrays(column, scale)
        self.h, self.out_s = h_ms / 1000.0, out_ms / 1000.0
        self.sigma, self.offset = float(sigma), 0.5 if sigmoid == "centred" else 0.0
        on = np.zeros(9)
        on[4:] = 1.0
        on[list(NOISE_LAYERS[noise])] = 1.0
        self.noise_sd = on * self.p.c * self.sigma            # SD of u_i
        self._noise_inc = math.sqrt(self.h) * self.noise_sd / self.p.tau_s
        self.stim_pop = POPULATIONS.index(stim_site)
        # A = fraction * SD of the stimulated population's noise, C_stim sigma (Eq. 6-7)
        self.stim_sd = self.p.c[self.stim_pop] * self.sigma
        self._stim_gain = (math.sqrt(self.h) if stim_scaling == "as_noise" else self.h) \
            * self.stim_sd / self.p.tau_s[self.stim_pop]
        tgt, src = np.nonzero(self.p.local_hz)
        self._local = (tgt, src, self.p.local_hz[tgt, src])
        tn, sn = np.nonzero(self.p.omega_hz)
        # source outputs are kept per step, so delays land on the nearest whole step
        self.lag = np.rint(self.p.delay_s[tn, sn] / self.h).astype(np.int64)
        self._net = (tn, sn, self.p.omega_hz[tn, sn], self.lag, np.array(INPUT_POP)[tn])
        self._src_pop = np.array(SOURCE_POP)
        self.reset(seed)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.v, self.x = np.zeros(9), np.zeros(9)
        self._ring = np.zeros((int(self.lag.max(initial=0)) + 1, len(SOURCES)))
        self._pos = 0

    def run(self, n: int, amplitude: float = 0.0, frequency_hz: float = 18.0, phase_rad: float = 0.0) -> np.ndarray:
        """Advance `n` output samples; the stimulus is amplitude * SD * sin(phase + 2 pi f t), t from now."""
        out = np.empty((n, 9))
        w = 2.0 * math.pi * frequency_hz * self.h
        chunk = max(1, 200_000 // self.every)
        for a in range(0, n, chunk):
            m = min(chunk, n - a)
            xi = self.rng.standard_normal((m * self.every, 9))
            self._pos = _advance(self.v, self.x, self._ring, self._pos, out[a:a + m], xi, self.every, self.h,
                                 self.p.tau_s, *self._local, *self._net, self.slope, self.offset, self._noise_inc,
                                 self.stim_pop, amplitude * self._stim_gain, w,
                                 phase_rad + w * a * self.every, self._src_pop)
        if not np.isfinite(self.v).all():
            raise FloatingPointError("the state is no longer finite: step too large for these slopes")
        return out
