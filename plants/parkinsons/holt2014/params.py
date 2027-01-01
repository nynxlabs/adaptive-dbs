"""The fitted responses of the STN and GPe, from Table 1 of Holt & Netoff (2014)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SAMPLE_MS = 1.0  # ms per sample: our choice


@dataclass(frozen=True)
class Term:
    """One damped wave of a response: amplitude * gamma^k * cos or sin(omega k), k samples after its start (§ 2.2.1)."""

    kind: Literal["cos", "sin"]
    delay: int  # samples from the pulse to the start of the wave
    omega: float  # rad per sample
    gamma: float  # factor per sample
    amplitude: float  # change in firing rate, as a share of its mean


@dataclass(frozen=True)
class State:
    """`stn` is the STN's response to a pulse in the GPe, `gpe` the GPe's to a pulse in the STN. Each is a sum of two waves."""

    stn: tuple[Term, Term]
    gpe: tuple[Term, Term]


PD = State(
    stn=(Term("cos", delay=3, omega=0.1824, gamma=0.9651, amplitude=-0.0297),
         Term("sin", delay=9, omega=0.2236, gamma=0.9510, amplitude=-0.0512)),
    gpe=(Term("cos", delay=7, omega=0.2288, gamma=0.9664, amplitude=0.0445),
         Term("cos", delay=3, omega=0.3357, gamma=0.8310, amplitude=0.1585)),
)

HEALTHY = State(
    stn=(Term("cos", delay=3, omega=0.1555, gamma=0.9607, amplitude=-0.0282),
         Term("sin", delay=9, omega=0.1953, gamma=0.9499, amplitude=-0.0567)),
    gpe=(Term("cos", delay=6, omega=0.1775, gamma=0.9604, amplitude=0.0422),
         Term("cos", delay=3, omega=0.2979, gamma=0.8204, amplitude=0.1516)),
)
