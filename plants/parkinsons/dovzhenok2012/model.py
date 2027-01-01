"""The STN, GPe and feedback neuron with two delays (Dovzhenok & Rubchinsky 2012, Methods).

Fixed-step RK4. The feedback neuron's two synaptic variables are stored every step, value and slope, and
read back tau_s and tau_g later with a cubic at the half step, so the delays keep the method's order.
Delaying s_F or the voltage behind it is the same thing: s_F depends on that voltage alone.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from .params import FEEDBACK, G_AHP_GPE, RELAY, SYN_EXC, SYN_INH, V_FG, V_FS, V_GS, V_SG, Circuit

DT_MS = 0.01  # our choice: we didn't find one in the paper
CELLS = ("stn", "gpe", "feedback")
# state: 0-5 STN V, n, h, r, [Ca], s; 6-11 the same for GPe; 12 feedback V; 13, 14 its gates (n and unused, or
# the relay's h and r); 15 its excitatory (to STN) and 16 its inhibitory (to GPe) synaptic variable
N_STATE = 17
VOLTAGES = (0, 6, 12)

_CELL_ORDER = (
    "C", "I_app", "g_L", "g_K", "g_Na", "g_T", "g_Ca", "V_L", "V_K", "V_Na", "V_Ca",
    "tau0_n", "tau1_n", "theta_tau_n", "sigma_tau_n", "phi_n", "theta_n", "sigma_n",
    "tau0_h", "tau1_h", "theta_tau_h", "sigma_tau_h", "phi_h", "theta_h", "sigma_h", "theta_m", "sigma_m",
    "tau0_r", "tau1_r", "theta_tau_r", "sigma_tau_r", "phi_r", "theta_r", "sigma_r",
    "theta_a", "sigma_a", "theta_b", "sigma_b", "theta_s", "sigma_s", "k_1", "k_Ca", "eps")


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _sig(v, theta, sigma):
    return 1.0 / (1.0 + math.exp(-(v - theta) / sigma))


@njit(cache=True, nogil=True, error_model="numpy")
def _b_inf(r, theta, sigma):
    return 1.0 / (1.0 + math.exp((r - theta) / sigma)) - 1.0 / (1.0 + math.exp(-theta / sigma))


@njit(cache=True, nogil=True, error_model="numpy")
def _cell(x, o, d, p, g_ahp, use_b, i_in):
    """STN or GPe neuron at offset o: fills d[o:o+5]. `i_in` is the current put in (pA/um^2)."""
    (C, I_app, g_L, g_K, g_Na, g_T, g_Ca, V_L, V_K, V_Na, V_Ca,
     t0n, t1n, ttn, stn, phn, thn, sn, t0h, t1h, tth, sth, phh, thh, sh, thm, sm,
     t0r, t1r, ttr, str_, phr, thr, sr, tha, sa, thb, sb, ths, ss, k1, kca, eps) = p
    v, n, h, r, ca = x[o], x[o + 1], x[o + 2], x[o + 3], x[o + 4]
    rr = _b_inf(r, thb, sb) if use_b else r
    i_t = g_T * _sig(v, tha, sa) ** 3 * rr * (v - V_Ca)
    i_ca = g_Ca * _sig(v, ths, ss) ** 2 * (v - V_Ca)
    d[o] = (-g_L * (v - V_L) - g_K * n ** 4 * (v - V_K) - g_Na * _sig(v, thm, sm) ** 3 * h * (v - V_Na)
            - i_t - i_ca - g_ahp * ca / (ca + k1) * (v - V_K) + I_app + i_in) / C
    d[o + 1] = phn * (_sig(v, thn, sn) - n) / (t0n + t1n * _sig(v, ttn, stn))
    d[o + 2] = phh * (_sig(v, thh, sh) - h) / (t0h + t1h * _sig(v, tth, sth))
    d[o + 3] = phr * (_sig(v, thr, sr) - r) / (t0r + t1r * _sig(v, ttr, str_))
    d[o + 4] = eps * (-i_ca - i_t - kca * ca)


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _syn(s, v, q):
    thH, sH, th, alpha, beta = q
    return alpha * _sig(v - th, thH, sH) * (1.0 - s) - beta * s


@njit(cache=True, nogil=True, error_model="numpy")
def _rhs(x, d, ps, pg, pf, relay, g, qe, qi, s_fs, s_fg, i_stn):
    """`s_fs`, `s_fg`: the feedback neuron's synaptic variables as they reach STN and GPe (delayed)."""
    g_FG, g_GS, g_SF, g_FS, g_SG, g_ahp_s, g_ahp_g, v_gs, v_fs, v_sg, v_fg, v_sf = g
    _cell(x, 0, d, ps, g_ahp_s, True, i_stn - g_GS * x[11] * (x[0] - v_gs) - g_FS * s_fs * (x[0] - v_fs))
    _cell(x, 6, d, pg, g_ahp_g, False, -g_SG * x[5] * (x[6] - v_sg) - g_FG * s_fg * (x[6] - v_fg))
    d[5] = _syn(x[5], x[0], qe)
    d[11] = _syn(x[11], x[6], qi)
    v = x[12]
    i_sf = g_SF * x[5] * (v - v_sf)
    if relay:
        (C, I_app, g_L, g_K, g_Na, g_T, V_L, V_K, V_Na, V_T, ta, tha, sa, tb, thb, sb, t0r, t1r, ttr, str_,
         thm, sm, thp, sp, thh, sh, thr, sr) = pf
        h, r = x[13], x[14]
        d[12] = (-g_L * (v - V_L) - g_Na * _sig(v, thm, sm) ** 3 * h * (v - V_Na)
                 - g_K * (0.75 * (1.0 - h)) ** 4 * (v - V_K) - g_T * _sig(v, thp, sp) ** 2 * r * (v - V_T)
                 - i_sf + I_app) / C
        d[13] = (_sig(v, thh, -sh) - h) * (ta * math.exp(-(v - tha) / sa) + tb * _sig(v, thb, sb))
        d[14] = (_sig(v, thr, -sr) - r) / (t0r + t1r * math.exp(-(v - ttr) / str_))
    else:
        C, I_app, g_L, g_K, g_Na, V_L, V_K, V_Na, tn, thn, sn, thm, sm = pf[:13]
        d[12] = (-g_L * (v - V_L) - g_K * x[13] * (v - V_K) - g_Na * _sig(v, thm, sm) * (v - V_Na)
                 - i_sf + I_app) / C
        d[13] = (_sig(v, thn, sn) - x[13]) / tn
        d[14] = 0.0
    d[15] = _syn(x[15], v, qe)
    d[16] = _syn(x[16], v, qi)


@njit(cache=True, nogil=True, error_model="numpy")
def _advance(x, ring, k0, n, every, dt, nds, ndg, stim, ps, pg, pf, relay, g, qe, qi, out):
    """n steps from step k0. `ring[j]` = (s_FS, s_FG, their slopes) at step j mod len(ring). Fills `out` with the
    state after every `every` steps. `stim[i]` = mean stimulation current into the STN over step i (or empty)."""
    size = ring.shape[0]
    a, b, c, d, y = np.empty(N_STATE), np.empty(N_STATE), np.empty(N_STATE), np.empty(N_STATE), np.empty(N_STATE)
    half = 0.5 * dt
    sh = s1 = gh = g1 = 0.0
    for i in range(n):
        k = k0 + i
        u = stim[i] if len(stim) else 0.0
        ring[k % size, 0], ring[k % size, 1] = x[15], x[16]
        s0, g0 = ring[(k - nds) % size, 0], ring[(k - ndg) % size, 1]
        _rhs(x, a, ps, pg, pf, relay, g, qe, qi, s0, g0, u)
        ring[k % size, 2], ring[k % size, 3] = a[15], a[16]
        # delayed values at the half and full step; a zero delay reads the running stage instead
        if nds:
            i0, i1 = (k - nds) % size, (k - nds + 1) % size
            sh = ring[i0, 0]  # before t = 0: constant, whatever the slope at 0
            if k >= nds:
                sh = 0.5 * (ring[i0, 0] + ring[i1, 0]) + dt / 8.0 * (ring[i0, 2] - ring[i1, 2])
            s1 = ring[i1, 0]
        if ndg:
            i0, i1 = (k - ndg) % size, (k - ndg + 1) % size
            gh = ring[i0, 1]  # before t = 0: constant, whatever the slope at 0
            if k >= ndg:
                gh = 0.5 * (ring[i0, 1] + ring[i1, 1]) + dt / 8.0 * (ring[i0, 3] - ring[i1, 3])
            g1 = ring[i1, 1]
        for j in range(N_STATE):
            y[j] = x[j] + half * a[j]
        _rhs(y, b, ps, pg, pf, relay, g, qe, qi, sh if nds else y[15], gh if ndg else y[16], u)
        for j in range(N_STATE):
            y[j] = x[j] + half * b[j]
        _rhs(y, c, ps, pg, pf, relay, g, qe, qi, sh if nds else y[15], gh if ndg else y[16], u)
        for j in range(N_STATE):
            y[j] = x[j] + dt * c[j]
        _rhs(y, d, ps, pg, pf, relay, g, qe, qi, s1 if nds else y[15], g1 if ndg else y[16], u)
        for j in range(N_STATE):
            x[j] += dt / 6.0 * (a[j] + 2.0 * b[j] + 2.0 * c[j] + d[j])
        if (i + 1) % every == 0:
            out[(i + 1) // every - 1] = x


def _steps(ms: float, dt: float, what: str) -> int:
    n = round(ms / dt)
    if n < 0 or not math.isclose(n * dt, ms, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{what} = {ms} ms is not a whole number of {dt} ms steps")
    return n


def steady_gates(circuit: Circuit, v_stn: float, v_gpe: float, v_fb: float, ca_stn: float, ca_gpe: float) -> np.ndarray:
    """A start: gates at their steady state for the given voltages, synapses closed."""
    def sig(v, th, s):
        return 1.0 / (1.0 + math.exp(-(v - th) / s))

    x = np.zeros(N_STATE)
    for o, v, ca, p in ((0, v_stn, ca_stn, circuit.stn), (6, v_gpe, ca_gpe, circuit.gpe)):
        x[o:o + 5] = v, *(sig(v, p[f"theta_{g}"], p[f"sigma_{g}"]) for g in "nhr"), ca
    x[12] = v_fb
    if circuit.feedback == "relay":
        x[13], x[14] = (sig(v_fb, RELAY[f"theta_{g}"], -RELAY[f"sigma_{g}"]) for g in "hr")
    else:
        x[13] = sig(v_fb, FEEDBACK["theta_n"], FEEDBACK["sigma_n"])
    return x


def random_start(circuit: Circuit, seed: int) -> np.ndarray:
    """Our starting states (we didn't find the paper's): voltages uniform in -80 to -50 mV, calcium uniform in 0 to 1,
    gates at steady state, synapses closed. The only thing a seed changes."""
    rng = np.random.default_rng(seed)
    v = rng.uniform(-80.0, -50.0, 3)
    return steady_gates(circuit, *v, *rng.uniform(0.0, 1.0, 2))


class Network:
    """One circuit, advanced in pieces. The feedback neuron's synapses sit at their starting value before t = 0."""

    def __init__(self, circuit: Circuit, x0: np.ndarray, dt: float = DT_MS):
        self.circuit, self.dt, self.k = circuit, dt, 0
        self.x = np.array(x0, dtype=float)
        if self.x.shape != (N_STATE,):
            raise ValueError(f"the state has {N_STATE} entries")
        self._nds, self._ndg = _steps(circuit.tau_s_ms, dt, "tau_s"), _steps(circuit.tau_g_ms, dt, "tau_g")
        self._ring = np.zeros((max(self._nds, self._ndg) + 2, 4))
        self._ring[:, 0], self._ring[:, 1] = self.x[15], self.x[16]
        s = circuit.strengths
        relay = circuit.feedback == "relay"
        self._args = (
            tuple(float(circuit.stn[k]) for k in _CELL_ORDER), tuple(float(circuit.gpe[k]) for k in _CELL_ORDER),
            _FB[circuit.feedback], relay,
            tuple(map(float, (s.g_FG, s.g_GS, s.g_SF, s.g_FS, s.g_SG, s.g_AHP, G_AHP_GPE,
                              V_GS, V_FS, V_SG, V_FG, circuit.V_SF))),
            tuple(SYN_EXC.values()), tuple(SYN_INH.values()))

    @property
    def t_ms(self) -> float:
        return self.k * self.dt

    def derivative(self, x: np.ndarray, s_fs: float, s_fg: float, i_stn: float = 0.0) -> np.ndarray:
        d = np.empty(N_STATE)
        _rhs(np.asarray(x, dtype=float), d, *self._args, float(s_fs), float(s_fg), float(i_stn))
        return d

    def advance(self, n: int, every: int = 1, stim: np.ndarray | None = None) -> np.ndarray:
        """n steps; returns the state after every `every` steps. `stim`: mean current into the STN per step."""
        if n % every:
            raise ValueError("n must be a whole number of `every`")
        stim = np.empty(0) if stim is None else np.asarray(stim, dtype=float)
        if len(stim) not in (0, n):
            raise ValueError("stim needs one value per step")
        out = np.empty((n // every, N_STATE))
        _advance(self.x, self._ring, self.k, n, every, self.dt, self._nds, self._ndg, stim, *self._args, out)
        self.k += n
        return out


# one length for both, so the compiled code sees one type
_FB_LEN = len(RELAY)
_FB = {"relay": tuple(RELAY.values()), "simple": tuple(FEEDBACK.values()) + (0.0,) * (_FB_LEN - len(FEEDBACK))}


def simulate(circuit: Circuit, x0: np.ndarray, t_ms: float, *, skip_ms: float = 0.0, sample_ms: float = 0.1,
             dt: float = DT_MS) -> np.ndarray:
    """Voltages (samples, (STN, GPe, feedback)) in mV every `sample_ms`, after `skip_ms`."""
    net = Network(circuit, x0, dt)
    if skip := _steps(skip_ms, dt, "skip"):
        net.advance(skip, every=skip)
    return net.advance(_steps(t_ms, dt, "run length"), every=_steps(sample_ms, dt, "sample period"))[:, VOLTAGES]


def simulate_many(circuits: list[Circuit], starts: list[np.ndarray], *args, workers: int = 1, reduce=None, **kw) -> list:
    """`simulate` for each circuit on `workers` threads (the compiled loop frees the GIL). `reduce` turns each
    run's voltages into something small as it finishes."""
    def one(job):
        v = simulate(job[0], job[1], *args, **kw)
        return v if reduce is None else reduce(v)

    with ThreadPoolExecutor(max(1, workers)) as pool:
        return list(pool.map(one, zip(circuits, starts, strict=True)))
