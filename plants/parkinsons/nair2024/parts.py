"""Equations of Nair & Chakravarthy 2024, one function each. "S" is the supplement.

A constant we didn't find a value for is a required argument, never a default. README.md lists the
equations that aren't built yet.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import Izhikevich


# ---------------------------------------------------------------- STN-GPe

def izhikevich_rhs(v, u, cell: Izhikevich, current):
    """dV/dt and dU/dt (per ms) for V in mV (Eq. 15-16, 28-29).

    current is everything those equations add after 140: for the GPe, I_GPe and y_D2; for the STN, I_STN.
    """
    v, u = np.asarray(v, float), np.asarray(u, float)
    return 0.04 * v**2 + 5.0 * v - u + 140.0 + current, cell.a * (cell.b * v - u)


def izhikevich_reset(v, u, cell: Izhikevich, *, v_peak: float):
    """Where V > v_peak: V = c, U = U + d (Eq. 17, 30). Returns V, U, spiked."""
    v, u = np.asarray(v, float), np.asarray(u, float)
    spiked = v > v_peak
    return np.where(spiked, cell.c, v), np.where(spiked, u + cell.d, u), spiked


@dataclass(frozen=True)
class DopamineMap:
    r_stn: float
    r_gpe: float
    w_sg: float
    w_gs: float
    i_gpe: float  # pA


def dopamine_map(da: float) -> DopamineMap:
    """Radii, STN-GPe weights and GPe current at dopamine level da, 0.1 to 0.9 (Eq. 34-36).

    S Tables 2 and 3 give values by condition instead: params.BEHAVIOUR and params.SPECTRUM.
    """
    if not 0.1 <= da <= 0.9:
        raise ValueError(f"da={da} is outside the paper's range 0.1 to 0.9")
    x = (da - 0.1) / 0.8
    return DopamineMap(r_stn=10.0 - 9.89 * x, r_gpe=0.22 + 19.78 * x, w_sg=7.92 + 1.18 * x,
                       w_gs=29.7 + 170.5 * x, i_gpe=3.0 + 3.0 * x)


def lateral_weights(shape: tuple[int, int], *, w_max: float, radius: float) -> np.ndarray:
    """W[ij, pq] = w_max exp(-d^2 / radius) over a flattened array (Eq. 33, 37).

    The radius enters as R, not R^2. Each cell's connection to itself (d = 0) is included; set the
    diagonal to 0 to leave it out.
    """
    i, j = (g.ravel() for g in np.indices(shape))
    d2 = (i[:, None] - i[None, :]) ** 2 + (j[:, None] - j[None, :]) ** 2
    return w_max * np.exp(-d2 / radius)


# ---------------------------------------------------------------- value, GPi, CANN output

def value(x_target, x_arm, *, sigma_v: float) -> float:
    """V_arm = exp(-|x_target - x_arm|^2 / sigma_v^2) (Eq. 9)."""
    d = np.asarray(x_target, float) - np.asarray(x_arm, float)
    return float(np.exp(-np.sum(d**2) / sigma_v**2))


def value_difference(v_now: float, v_before: float, *, da_low: float | None = None) -> float:
    """delta_val (Eq. 8), held at or below da_low in PD (Eq. 32). None = no limit."""
    delta = v_now - v_before
    return delta if da_low is None else min(delta, da_low)


def gpi_output(y_d1, y_stn, *, a_d1: float, a_d2: float):
    """Y_GPi = a_d1 y_D1 + a_d2 y_STN (Eq. 39)."""
    return a_d1 * np.asarray(y_d1, float) + a_d2 * np.asarray(y_stn, float)


def cann_output(g, *, b: float, n: float) -> np.ndarray:
    """G = g^2 / (1 + (2 pi / n^2) b sum g^2) (Eq. 2, 40), the layers of the motor cortex and thalamus.

    n is the paper's "network size". Whether to pass the side of the layer or its number of cells is
    your choice: we haven't made ours yet.
    """
    g2 = np.asarray(g, float) ** 2
    return g2 / (1.0 + 2.0 * np.pi / n**2 * b * g2.sum())


# ---------------------------------------------------------------- arm (S Eq. 1-8)

@dataclass(frozen=True)
class Arm:
    """Segment and lever lengths, one length unit throughout."""

    l_sh: float
    l_el: float
    a_sh: float
    b_sh: float
    a_el: float
    b_el: float


def joint_angles(phi) -> np.ndarray:
    """Shoulder and elbow angle (rad) from activations [Sh Ag, Sh An, El Ag, El An] (S Eq. 1-2)."""
    sh_ag, sh_an, el_ag, el_an = np.asarray(phi, float)
    return np.array([sh_ag - sh_an, el_ag - el_an]) * np.pi / 2 + np.pi / 2


def muscle_lengths(theta, arm: Arm) -> np.ndarray:
    """[Sh Ag, Sh An, El Ag, El An] lengths (S Eq. 3-6)."""
    out = []
    for angle, a, b in ((theta[0], arm.a_sh, arm.b_sh), (theta[1], arm.a_el, arm.b_el)):
        cross = 2 * a * b * np.cos(angle)
        out += [np.sqrt(a * a + b * b + cross), np.sqrt(a * a + b * b - cross)]
    return np.array(out)


def hand_position(theta, arm: Arm) -> np.ndarray:
    """End effector (x1, x2) (S Eq. 7-8). The upper arm enters as l_sh - a_sh."""
    upper, total = arm.l_sh - arm.a_sh, theta[0] + theta[1]
    return np.array([upper * np.cos(theta[0]) + arm.l_el * np.cos(total),
                     upper * np.sin(theta[0]) + arm.l_el * np.sin(total)])


# ---------------------------------------------------------------- DBS spread, synchrony

def dbs_spread(shape: tuple[int, int], *, centre: tuple[float, float], sigma: float) -> np.ndarray:
    """Share of the DBS current each neuron gets, 1 at the centre (Eq. 44). Multiply by your amplitude."""
    i, j = np.indices(shape)
    return np.exp(-((i - centre[0]) ** 2 + (j - centre[1]) ** 2) / sigma**2)


def spike_phase(spike_times, t) -> np.ndarray:
    """Phase (rad) at times t, 0 to 2 pi between consecutive spikes (S Eq. 21).

    NaN before the first and from the last spike on, where there are no two spikes to sit between.
    """
    s, t = np.asarray(spike_times, float), np.asarray(t, float)
    if s.size < 2:
        return np.full(t.shape, np.nan)
    k = np.searchsorted(s, t, side="right") - 1
    inside = (k >= 0) & (k < s.size - 1)
    k = np.clip(k, 0, s.size - 2)
    return np.where(inside, 2 * np.pi * (t - s[k]) / (s[k + 1] - s[k]), np.nan)


def synchrony(phases) -> np.ndarray:
    """R_sync(t) from phases of shape (neurons, times) (S Eq. 22).

    NaN wherever any neuron has no phase; that's our choice.
    """
    return np.abs(np.exp(1j * np.asarray(phases, float)).mean(axis=0))
