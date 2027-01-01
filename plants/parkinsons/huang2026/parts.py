"""Synaptic gates, applied current, DBS pulses and readouts that Huang et al. (2026) define."""
from __future__ import annotations

import numpy as np

from .params import DBS_HZ, DBS_PHASE_MS, DBS_UA_CM2, I_APP_MEAN, I_APP_VARIANCE, SPIKE_MV

KICK_MV = -10.0  # Table S1: STN and GPi synapses fire when V rises through this
KICK_K = {"GPi": 0.30, "STN": 0.43}  # Table S1


def gate_rate(population: str, r, v, *, anesthesia: float = 1.0):
    """dR/dt per ms of the synapses driven by the sending cell's voltage (Table S1).

    `anesthesia` is the table's A: 1, or 4 under propofol.
    """
    if population in ("PY", "TC", "RET"):  # AMPA
        return 5 * (1 + np.tanh(v / 4)) * (1 - r) - r / 2
    if population in ("LTS", "cFS", "RE"):
        return 2 * (1 + np.tanh(v / 4)) * (1 - r) - r / (5 * anesthesia)
    if population in ("sFS", "dMSN", "iMSN", "GPe"):
        return 2 / (1 + np.exp(-(v + 37) / 2)) * (1 - r) - 0.04 * r / anesthesia
    raise ValueError(f"{population} doesn't use this kind of synapse")


def kicked_gate_rate(population: str, r, z, *, anesthesia: float = 1.0):
    """(dR/dt, dZ/dt) of the STN and GPi synapses between spikes (Table S1). Only GPi's decay takes A."""
    if population not in KICK_K:
        raise ValueError(f"{population} doesn't use this kind of synapse")
    return z, -0.4 * z - 0.04 * r / (anesthesia if population == "GPi" else 1.0)


def kick(population: str) -> float:
    """How much Z jumps at each upward crossing of KICK_MV.

    The table has u = k [5 exp(-1)]^-1 r_dt. We haven't found what r_dt stands for. Our choice is one over the time
    step: u is then an impulse of area k e / 5, and one spike makes R peak at exactly k (A = 1).
    """
    return KICK_K[population] * np.e / 5


def applied_current(rng: np.random.Generator, population: str, size=None, *, pd: bool):
    """I_app from its normal distribution (Table S1), uA/cm2.

    We haven't found whether it's drawn once per cell or at every step: one draw per call.
    """
    return rng.normal(I_APP_MEAN[population][int(pd)], np.sqrt(I_APP_VARIANCE), size)


def dbs_current(t_ms, *, positive_first: bool, gap_ms: float, amplitude: float = DBS_UA_CM2):
    """Biphasic, charge-balanced 130 Hz pulses of 0.06 ms per phase, uA/cm2 (Section 2.3.1).

    We haven't found which phase comes first, or any gap between them, so both have to be given.
    The first pulse starts at t = 0 (our choice).
    This only samples the pulses at `t_ms`. On a fixed time step the two phases of a pulse can get unequal numbers
    of samples, so check the charge balance of your own run.
    """
    into = np.mod(np.asarray(t_ms, dtype=float), 1000 / DBS_HZ)
    second = DBS_PHASE_MS + gap_ms
    sign = 1.0 if positive_first else -1.0
    return amplitude * sign * ((into < DBS_PHASE_MS).astype(float)
                               - ((into >= second) & (into < second + DBS_PHASE_MS)))


def spike_steps(v, threshold: float = SPIKE_MV):
    """Indices where V has just risen through the threshold (Section 2.3.2). `v` is one cell's trace."""
    v = np.asarray(v)
    return np.flatnonzero((v[:-1] < threshold) & (v[1:] >= threshold)) + 1


def band_power(freqs_hz, psd, band: tuple[float, float]) -> float:
    """Trapezoid sum of a raw spectrum over a band (Supplementary Methods S1).

    We haven't found how the spectrum is made, so that's the caller's.
    """
    freqs_hz, psd = np.asarray(freqs_hz), np.asarray(psd)
    inside = (freqs_hz >= band[0]) & (freqs_hz <= band[1])
    return float(np.trapezoid(psd[inside], freqs_hz[inside]))
