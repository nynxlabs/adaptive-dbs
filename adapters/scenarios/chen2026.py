"""The circuit settings, targets and scores of Chen et al. 2026 (Data Research 10(1):58, CC BY 4.0).

Written from the paper only. The circuit is the Kumaravelu et al. 2016 network with three
conductances moved by one disease variable, `pd`, from 0 (healthy) to 1 (§2.1).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from adapters.interface import Observation, SignalSpec
from plants.parkinsons.kumaravelu2016.analysis import band_power, population_spectrum
from plants.parkinsons.kumaravelu2016.controlled import UNITS, WINDOW_MS, ControlledPlant

START_S, END_S = 2.0, 30.0            # §4.1: stimulation from 2 s, trials of 30 s
TARGET = 110.0                        # §3.3
OPEN_LOOP_HZ = 130.0                  # §3.3
BAND_HZ = (13.0, 35.0)                # §1
STEPS = ((0.0, 110.0), (10.0, 150.0), (15.0, 120.0), (20.0, 160.0), (25.0, 130.0))   # §4.2
SIGNAL = "gpi_beta_power_13_35"


def step_target(t_s: float) -> float:
    """§4.2: 110, 150, 120, 160, 130; the first change at 10 s, then every 5 s."""
    return next(v for t0, v in reversed(STEPS) if t_s >= t0 - 1e-9 or t0 == 0.0)


def conductances(pd: float) -> dict[str, float]:
    """§2.1, mS/cm2, under the names of the Kumaravelu plant's `overrides`."""
    if not 0.0 <= pd <= 1.0:
        raise ValueError("pd goes from 0 (healthy) to 1 (advanced)")
    return {"gm": 2.6 - 0.9 * pd, "gcostr_direct": 0.07 - 0.044 * pd, "ggege": 0.0125 + 0.0375 * pd}


class ChenCircuit(ControlledPlant):
    """The Kumaravelu 2016 plant set up as the paper describes: `ChenCircuit({"pd": 1.0}, seed)`.

    `conductances`: "chen2026" takes the three values above; "kumaravelu2016" keeps that plant's own
    healthy (pd 0) or parkinsonian (pd 1) state. Other keys go to the plant. The signal is GPi beta
    power over 13-35 Hz. Its window, step and tapers are the plant's: we didn't find the paper's. It names the
    toolbox, Chronux.
    """

    def __init__(self, config: dict | None = None, seed: int = 0):
        config = dict(config or {})
        pd, source = float(config.pop("pd")), config.pop("conductances")
        if {"state", "overrides"} & set(config):
            raise ValueError("set pd and conductances, not state or overrides")
        if source == "chen2026":
            config |= {"state": "pd", "overrides": conductances(pd)}
        elif source == "kumaravelu2016" and pd in (0.0, 1.0):
            config["state"] = "pd" if pd else "healthy"
        else:
            raise ValueError("conductances must be 'chen2026', or 'kumaravelu2016' with pd 0 or 1")
        super().__init__(config, seed)
        spec = SignalSpec(SIGNAL, UNITS, self._caps.signals[0].rate_hz, "GPi 13-35 Hz band power, last 1 s")
        self._caps = replace(self._caps, signals=(spec,))

    def _power(self) -> float:
        t1 = self._net.t_ms
        f, psd = population_spectrum(self._gpi, 1, t1 - WINDOW_MS, t1)
        return float(band_power(f, psd, *BAND_HZ)[0])

    def _observe(self, start: int, power: list[float]) -> Observation:
        dt = self._caps.min_step_s
        return Observation(start * dt, self._n * dt, {SIGNAL: np.array(power)}, {SIGNAL: self._caps.signals[0]})


def _during(t, x) -> np.ndarray:
    t, x = np.asarray(t), np.asarray(x)
    return x[(t > START_S + 1e-9) & (t <= END_S + 1e-9)]


def mean_beta(t, beta) -> float:
    """Eq. (6), over the time with stimulation (our choice of window)."""
    return float(np.mean(_during(t, beta)))


def relative_error(t, beta, target) -> float:
    """Eq. (8): the mean of |beta - target| / target, over the time with stimulation."""
    y, ref = _during(t, beta), _during(t, [target(s) for s in t])
    return float(np.mean(np.abs(y - ref) / ref))


def mean_frequency(pulse_times_s) -> float:
    """Eq. (7): pulses delivered over the stimulation time, Hz."""
    p = np.asarray(pulse_times_s)
    return float(np.sum((p >= START_S - 1e-9) & (p < END_S - 1e-9)) / (END_S - START_S))
