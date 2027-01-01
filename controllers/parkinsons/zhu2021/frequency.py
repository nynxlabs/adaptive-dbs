"""Closed-loop control of DBS frequency, one update per pulse (Zhu, Wang, Li, Liu & Grill 2021).

`PositionalPI`     P and PI, Eq. (10) without its D term
`RBFSupervisor`    P or PI plus a radial-basis-function network that learns to take over from it, Eq. (11)-(19)

The timing is `PulseTimed`, shared with Su et al. 2019: one update after each pulse, the frequency kept
between 5 and 200 Hz and starting at 5 Hz. We take the error as e = beta - reference, so beta power above the
reference raises the frequency: our choice.

Source: Front Neurosci 15:750806 (CC BY 4.0), written from the paper only. What we didn't find in it is a
required argument; README.md lists what we use. licenses.yaml: `controller.zhu2021`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from adapters.interface import SignalNeed, StimCommand
from controllers.parkinsons.su2019.frequency import PulseTimed, Reference

ZHU_PULSE = StimCommand(amplitude=300.0, pulse_width_ms=0.3)  # uA/cm2, into the GPi neurons


class PositionalPI(PulseTimed):
    """Zhu et al. 2021, Eq. (10) without the D term: u = kp e + ki * integral of e, clamped.

    `integral_in` says what the integral sums: e times the interval in seconds ("s"), in milliseconds
    ("ms"), or e once per update ("updates"). We didn't find which, so it's required when ki isn't 0. We
    found no bias and no anti-windup, so there are none.
    """

    def __init__(self, biomarker: SignalNeed, reference: Reference, *, kp: float, ki: float = 0.0,
                 integral_in: Literal["s", "ms", "updates"] | None = None, **kw):
        if ki != 0 and integral_in not in ("s", "ms", "updates"):
            raise ValueError("ki needs integral_in: 's', 'ms' or 'updates'")
        self.kp, self.ki, self.integral_in = kp, ki, integral_in
        super().__init__(biomarker, reference, **kw)

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self.integral = 0.0

    def _law(self, e, e_lagged, reference, elapsed_s):
        self.integral += e * {"s": elapsed_s, "ms": 1000.0 * elapsed_s}.get(self.integral_in, 1.0)
        return self.kp * e + self.ki * self.integral


# Zhu et al., after Eq. (12)
ZHU_CENTERS = (-2.0, -1.0, 0.0, 1.0, 2.0)
ZHU_WIDTHS = (5.0,) * 5
ZHU_ETA, ZHU_ALPHA = 0.30, 0.05


@dataclass(frozen=True)
class RBFSettings:
    """The network. Everything without a default is our choice to make (README.md).

    `input_offset`, `input_scale`: the network's input is x = (reference - offset) / scale. Fig. 2
        draws the reference as the input.
    `momentum`: what the momentum term on weights and widths takes from the last two values, their
        "difference" (ours) or their "sum". For the centers it's the difference either way.
    """

    centers: tuple[float, ...]
    widths: tuple[float, ...]
    input_offset: float
    input_scale: float
    momentum: Literal["difference", "sum"]
    eta: float = ZHU_ETA
    alpha: float = ZHU_ALPHA

    def __post_init__(self):
        if len(self.centers) != len(self.widths) or not self.centers:
            raise ValueError("need one width per center")
        if self.input_scale == 0 or min(self.widths) <= 0:
            raise ValueError("input_scale can't be 0 and widths must be positive")
        if self.momentum not in ("difference", "sum"):
            raise ValueError("momentum must be 'difference' or 'sum'")


class RBFNetwork:
    """One input, Gaussian hidden nodes, one output; learns online by gradient descent."""

    def __init__(self, settings: RBFSettings):
        self.s = settings
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.c = np.array(self.s.centers, dtype=float)
        self.b = np.array(self.s.widths, dtype=float)
        self.w = np.random.default_rng(seed).uniform(0.0, 1.0, len(self.c))
        self._previous = (self.w.copy(), self.b.copy(), self.c.copy())

    def hidden(self, x: float) -> np.ndarray:
        """Eq. (11)."""
        return np.exp(-((x - self.c) ** 2) / (2.0 * self.b ** 2))

    def output(self, x: float) -> float:
        """Eq. (12)."""
        return float(self.hidden(x) @ self.w)

    def steps(self, x: float, error: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-eta dE/d(w, b, c) for E = error^2 / 2, error = u_rbf - u (Eq. 13, 14, 16, 18)."""
        h, d = self.hidden(x), x - self.c
        g = -self.s.eta * error * h
        return g, g * self.w * d ** 2 / self.b ** 3, g * self.w * d / self.b ** 2

    def learn(self, x: float, error: float) -> None:
        """Eq. (14)-(19), all three from the values before this update."""
        now, a = (self.w, self.b, self.c), self.s.alpha
        sign = (1.0, 1.0, -1.0) if self.s.momentum == "sum" else (-1.0,) * 3
        new = [v + dv + a * (v + k * old)
               for v, dv, old, k in zip(now, self.steps(x, error), self._previous, sign)]
        self._previous = now
        self.w, self.b, self.c = new


class RBFSupervisor(PositionalPI):
    """Zhu et al. 2021: u = u_p + u_rbf, where the network learns to bring u_p to zero.

    The paper runs it with kp = 0.1 and no integral. The network's error is u_rbf - u = -u_p, taken
    before the clamp, so that the error index is the u_p^2 / 2 the paper starts from. Each update
    uses the present weights for the output, then learns. `last` holds u_p and u_rbf.

    With a constant reference the hidden outputs hardly change, so u_rbf moves by about
    eta u_p sum(h^2) per update: the network then acts as an integral term. It has no limit of its own, so it
    keeps growing while the frequency is held at 200 Hz.
    """

    def __init__(self, biomarker: SignalNeed, reference: Reference, *, rbf: RBFSettings, **kw):
        self.network = RBFNetwork(rbf)
        super().__init__(biomarker, reference, **kw)

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self.network.reset(seed)
        self.last = {"u_p": 0.0, "u_rbf": 0.0}

    def _law(self, e, e_lagged, reference, elapsed_s):
        u_p = super()._law(e, e_lagged, reference, elapsed_s)
        x = (reference - self.network.s.input_offset) / self.network.s.input_scale
        u_rbf = self.network.output(x)
        self.network.learn(x, -u_p)
        self.last = {"u_p": u_p, "u_rbf": u_rbf}
        return u_p + u_rbf
