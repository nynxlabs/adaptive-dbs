"""The SiLIF-DBS controller of Siddique, Orłowski, Zhang & An 2026 (arXiv 2607.05453): the software
model of §III-B in the closed loop of §III-C, not the transistor circuit.

From the paper. A silicon neuron with a membrane V and a refractory node W (V_REFN):

    C_mem dV/dt = I_syn - (g_leak + g_rst(W)) V          (8)
    C_RF  dW/dt = -g_m7(V_RF) W                          (9)
    spike when V >= V_TH; then V <- 0, W <- max(W, V_ref,kick)         (10)-(11)
    g_leak = k_leak (V_LEAK - V_TN,leak)^2               (12)
    g_rst  = g_reset,max (W / V_DD)^p                    (13)
    g_m7   = k_m7 (V_RF - V_TN,m7)^2 + g_floor + g_add sat((V_knee - V_RF)/(V_knee - V_low))   (14)-(15)

with Table II's values and a fixed 0.5 us step. Every Ts = 20 ms the input current is set from the
beta ARV and held; the spikes n_k of the interval give a rate and an amplitude:

    r_k = alpha n_k/Ts + (1 - alpha) (n_k + ... + n_{k-4})/(5 Ts),  alpha = 0.7      (16)
    A_k = A_min + (A_max - A_min) sat(r_k / r_max),  0-3 mA, r_max = 250 Hz          (17)

What we didn't find in the paper, or had to read one way. Each is our choice and a constructor argument:

- `input_map`: how the ARV becomes I_syn. From the paper: it scales with I_base = 10 nA, and there are
  pulses only while the ARV is above the threshold.
  `"error"` (default): I = gain I_base max(0, (ARV - threshold)/threshold).
  `"gated_ratio"`: I = gain I_base ARV/threshold above the threshold, 0 otherwise.
  `"gated_constant"`: I = gain I_base above the threshold, 0 otherwise.
  `"ratio"`: I = gain I_base ARV/threshold, never gated.
- `gain` = 1. Never tune it to a result.
- `v_rf`: the loop's V_RF; default 0.26 V, the operating point of Fig. 2.
- `threshold_uV`: default 0.104.
- `m7_square`: `"as_printed"` (default) is Eq. (14); `"rectified"` is a change of ours that sets the square to 0
  below V_TN,m7.
- The amplitude computed from interval k's spikes is commanded at the end of the same call: the
  neuron is run ahead over the coming 20 ms, whose input is already fixed, and A_k applies during
  that interval, as in Eq. (17)-(18). `causal=True` applies A_{k-1} instead.
- V = W = 0 and no spikes at the start.

Numerics: V moves by the exact solution over each 0.5 us step with g held (exponential Euler,
our choice). W is exactly V_ref,kick after every spike, so g(W) is one fixed
curve of the time since the last spike; we tabulate its integrals and jump to the next crossing.
A test checks the jump against plain stepping, spike for spike.

Our implementation, from the arXiv version's text, equations and tables only. licenses.yaml:
`controller.siddique2026`.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

INPUT_MAPS = ("error", "gated_ratio", "gated_constant", "ratio")
M7_SQUARES = ("as_printed", "rectified")
THRESHOLD_UV = 0.104  # Fig. 7(c) legend, a printed number


@dataclass(frozen=True)
class SilifParams:
    """Table II, in SI units (V, F, A, S, s)."""

    v_dd: float = 1.8
    v_th: float = 0.5
    v_leak: float = 0.4
    c_mem: float = 1.0e-12
    c_rf: float = 1.0e-12
    i_base: float = 10e-9
    v_kick: float = 1.2
    v_tn_m7: float = 0.362
    k_m7: float = 1.65e-8
    v_tn_leak: float = 0.30
    k_leak: float = 4.0e-9
    g_reset_max: float = 2.0e-5
    p: float = 3.95
    g_floor: float = 3.0e-15
    g_add: float = 9.0e-11
    v_knee: float = 0.437
    v_low: float = 0.20

    def g_leak(self) -> float:
        """Eq. (12)."""
        return self.k_leak * (self.v_leak - self.v_tn_leak) ** 2

    def g_rst(self, w):
        """Eq. (13)."""
        return self.g_reset_max * (np.asarray(w) / self.v_dd) ** self.p

    def g_m7(self, v_rf: float, square: str = "as_printed") -> float:
        """Eq. (14)-(15)."""
        if square not in M7_SQUARES:
            raise ValueError(f"m7_square is one of {M7_SQUARES}")
        over = v_rf - self.v_tn_m7
        if square == "rectified":
            over = max(over, 0.0)
        boost = self.g_add * min(max((self.v_knee - v_rf) / (self.v_knee - self.v_low), 0.0), 1.0)
        return self.k_m7 * over**2 + self.g_floor + boost


TABLE_II = SilifParams()


@lru_cache(maxsize=32)
def _curves(p: SilifParams, g_m7: float, dt: float):
    """After a spike, at steps j = 0..n of size dt: L[j] = -ln of the membrane's decay from step 0, and
    U[j] = V at step j for 1 A held from V = 0 (V is linear in the current). n: g_rst < 1e-4 g_leak."""
    g_leak = p.g_leak()
    t_end = p.c_rf / g_m7 * max(math.log(float(p.g_rst(p.v_kick)) / (1e-4 * g_leak)) / p.p, 0.0)
    n = int(math.ceil(t_end / dt)) + 1
    g = g_leak + p.g_rst(p.v_kick * np.exp(-g_m7 / p.c_rf * dt * np.arange(n)))  # g at the start of each step
    x = g * dt / p.c_mem
    keep, gain = np.exp(-x), -np.expm1(-x) / g
    u = np.empty(n + 1)
    u[0] = v = 0.0
    for j, (a, b) in enumerate(zip(keep.tolist(), gain.tolist())):
        v = a * v + b
        u[j + 1] = v
    return np.concatenate([[0.0], np.cumsum(x)]), u


class SilifNeuron:
    """Eq. (8)-(15) under a piecewise-constant input current."""

    def __init__(self, v_rf: float, *, m7_square: str = "as_printed", params: SilifParams = TABLE_II,
                 dt_s: float = 0.5e-6):
        self.p, self.v_rf, self.m7_square, self.dt = params, float(v_rf), m7_square, float(dt_s)
        self.g_m7 = params.g_m7(self.v_rf, m7_square)
        self.g_leak = params.g_leak()
        self._x_leak = self.g_leak * self.dt / params.c_mem
        self.reset()

    def reset(self) -> None:
        self.v = 0.0
        self.phase: int | None = None  # steps since the last spike; None: none yet (W = 0)

    @property
    def w(self) -> float:
        """V_REFN now."""
        return 0.0 if self.phase is None else self.p.v_kick * math.exp(-self.g_m7 / self.p.c_rf * self.dt * self.phase)

    def _leak_only(self, i_syn: float, v: float, m: int) -> tuple[int | None, float]:
        """m steps with W's conductance gone: (step of the first crossing or None, V after m steps)."""
        v_inf = i_syn / self.g_leak
        if v_inf > self.p.v_th and m > 0:
            j = max(1, math.ceil(math.log((v_inf - v) / (v_inf - self.p.v_th)) / self._x_leak)) if v < self.p.v_th else 1
            if j <= m:
                return j, self.p.v_th
        return None, v_inf + (v - v_inf) * math.exp(-self._x_leak * m)

    def advance(self, i_syn: float, n_steps: int) -> list[int]:
        """Hold i_syn (A) for n_steps; return the steps (1..n_steps) at which it spiked."""
        if i_syn < 0:
            raise ValueError("the input current is >= 0")
        spikes, done = [], 0
        ld, u = _curves(self.p, self.g_m7, self.dt)
        end = len(u) - 1
        while done < n_steps:
            left = n_steps - done
            hit = None
            if self.phase is not None and self.phase < end:
                a = self.phase
                b = min(a + left, end)
                r = np.exp(ld[a] - ld[a + 1:b + 1])
                v = self.v * r + i_syn * (u[a + 1:b + 1] - u[a] * r)
                over = v >= self.p.v_th
                if over.any():
                    hit = int(np.argmax(over)) + 1
                else:
                    self.v, self.phase, done = float(v[-1]), b, done + b - a
                    continue
            else:
                hit, v_end = self._leak_only(i_syn, self.v, left)
                if hit is None:
                    self.v = v_end
                    self.phase = None if self.phase is None else self.phase + left
                    break
            done += hit
            spikes.append(done)
            self.v, self.phase = 0.0, 0
        return spikes

    def firing_rate(self, i_syn: float, duration_s: float = 1.0) -> float:
        """Steady firing rate (Hz) from rest: 1 / mean interval, the first interval left out."""
        self.reset()
        s = self.advance(i_syn, int(round(duration_s / self.dt)))
        return 0.0 if len(s) < 3 else (len(s) - 2) / ((s[-1] - s[1]) * self.dt)


@dataclass(frozen=True)
class SilifStep:
    """One controller call."""

    t_s: float
    x1: float | None          # the ARV read (plant units); None before the first sample
    x1_uV: float | None
    i_syn_nA: float
    spikes: int
    rate_hz: float            # Eq. (16)
    mu_mA: float              # Eq. (17), as commanded

    def to_dict(self) -> dict:
        return asdict(self)


class SilifController:
    """Beta ARV -> input current -> spikes -> rate -> amplitude. Emits `StimCommand(amplitude=mA)`."""

    def __init__(self, *, threshold_uV: float = THRESHOLD_UV, input_map: str = "error", gain: float = 1.0,
                 v_rf: float = 0.26, m7_square: str = "as_printed", causal: bool = False,
                 alpha: float = 0.7, window: int = 5, r_max_hz: float = 250.0,
                 amplitude_range_mA: tuple[float, float] = (0.0, 3.0), params: SilifParams = TABLE_II,
                 dt_s: float = 0.5e-6, control_period_s: float = 0.02, signal: str = "beta_arv",
                 units: str = "uV", to_uV: float = 1.0, amplitude_units: str | None = "mA", label: str = "silif"):
        if input_map not in INPUT_MAPS:
            raise ValueError(f"input_map is one of {INPUT_MAPS}")
        if threshold_uV <= 0 or gain <= 0 or r_max_hz <= 0 or window < 1 or not 0 <= alpha <= 1 or to_uV <= 0:
            raise ValueError("need positive threshold_uV, gain, r_max_hz, to_uV, window >= 1 and alpha in [0, 1]")
        lo, hi = (float(v) for v in amplitude_range_mA)
        if not 0 <= lo <= hi:
            raise ValueError("need 0 <= amplitude_range_mA[0] <= amplitude_range_mA[1]")
        self.steps = int(round(control_period_s / dt_s))
        if abs(self.steps * dt_s - control_period_s) > 1e-9 * control_period_s:
            raise ValueError("control_period_s must be a whole number of dt_s")
        self.threshold_uV, self.input_map, self.gain, self.causal = float(threshold_uV), input_map, float(gain), bool(causal)
        self.alpha, self.window, self.r_max_hz = float(alpha), int(window), float(r_max_hz)
        self.amplitude_range_mA, self.signal, self.to_uV, self.dt, self.label = (lo, hi), signal, float(to_uV), float(control_period_s), label
        self.neuron = SilifNeuron(v_rf, m7_square=m7_square, params=params, dt_s=dt_s)
        self.needs = ControllerNeeds(signals=(SignalNeed(signal, units, None),),
                                     stim_params=frozenset({StimParam.AMPLITUDE}),
                                     stim_ranges={StimParam.AMPLITUDE: self.amplitude_range_mA},
                                     amplitude_units=amplitude_units, control_period_s=self.dt)
        self.reset(0)

    def describe(self) -> dict:
        return {"class": type(self).__name__, "label": self.label, "threshold_uV": self.threshold_uV,
                "input_map": self.input_map, "gain": self.gain, "v_rf": self.neuron.v_rf,
                "m7_square": self.neuron.m7_square, "causal": self.causal, "alpha": self.alpha, "window": self.window,
                "r_max_hz": self.r_max_hz, "amplitude_range_mA": list(self.amplitude_range_mA),
                "params": asdict(self.neuron.p), "dt_s": self.neuron.dt, "control_period_s": self.dt,
                "signal": self.signal, "units": self.needs.signals[0].units, "to_uV": self.to_uV}

    def input_current(self, arv_uV: float) -> float:
        """I_syn (A) for a beta ARV (uV), by `input_map`."""
        x, scale = arv_uV / self.threshold_uV, self.gain * self.neuron.p.i_base
        if self.input_map == "error":
            return scale * max(x - 1.0, 0.0)
        if self.input_map == "ratio":
            return scale * max(x, 0.0)
        if x <= 1.0:
            return 0.0
        return scale * x if self.input_map == "gated_ratio" else scale

    # -- Controller protocol
    def reset(self, seed: int) -> None:
        self.k = 0
        self.neuron.reset()
        self.counts: deque[int] = deque([0] * self.window, maxlen=self.window)
        self._amp_next = self.amplitude_range_mA[0]
        self._x1: float | None = None
        self.last: SilifStep | None = None

    def act(self, observation: Observation) -> StimCommand:
        x = observation.latest(self.signal)
        if x is not None:
            self._x1 = float(x)
        x_uV = None if self._x1 is None else self._x1 * self.to_uV
        i_syn = 0.0 if x_uV is None else self.input_current(x_uV)
        n = len(self.neuron.advance(i_syn, self.steps))
        self.counts.append(n)
        rate = self.alpha * n / self.dt + (1 - self.alpha) * sum(self.counts) / (self.window * self.dt)
        lo, hi = self.amplitude_range_mA
        amp = lo + (hi - lo) * min(max(rate / self.r_max_hz, 0.0), 1.0)
        out = self._amp_next if self.causal else amp
        self._amp_next = amp
        self.last = SilifStep(t_s=self.k * self.dt, x1=self._x1, x1_uV=x_uV, i_syn_nA=i_syn * 1e9, spikes=n, rate_hz=rate, mu_mA=out)
        self.k += 1
        return StimCommand(amplitude=out)

    # -- checkpoints (pawtrace.checkpoint.Checkpointable)
    def state(self) -> dict:
        """Everything `act` changes, as plain numbers (exact in JSON)."""
        return {"k": self.k, "v": self.neuron.v, "phase": self.neuron.phase, "counts": list(self.counts),
                "amp_next": self._amp_next, "x1": self._x1, "last": None if self.last is None else self.last.to_dict()}

    def set_state(self, s: dict) -> None:
        self.k, self.neuron.v = int(s["k"]), float(s["v"])
        self.neuron.phase = None if s["phase"] is None else int(s["phase"])
        self.counts = deque((int(n) for n in s["counts"]), maxlen=self.window)
        self._amp_next = float(s["amp_next"])
        self._x1 = None if s["x1"] is None else float(s["x1"])
        self.last = None if s["last"] is None else SilifStep(**s["last"])

    def save_checkpoint(self, path) -> dict:
        return {**self.state(), "settings": self.describe()}

    def load_checkpoint(self, path, state: dict) -> None:
        mine = json.loads(json.dumps(self.describe()))
        if json.loads(json.dumps(state.get("settings"))) != mine:
            raise ValueError(f"checkpoint of a controller with other settings:\n  then {state.get('settings')}\n  now  {mine}")
        self.set_state(state)
