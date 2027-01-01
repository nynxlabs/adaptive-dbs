"""The Kromer 2023 network behind the shared `Plant` interface (adapters/README.md).

Stimulation is the paper's: pulses to the **cortex**, not to the STN. A pulse is an instant at which each
cortical cell spikes with a probability set by its distance from the stimulated site (Eq. 10). We
found no amplitude or width for it, so a controller sets only the pulse rate and on/off; `amplitude` stays 1
(the profile's printed peak) and `pulse_width_ms` one time step.

`sites` says where each pulse of the train goes: (coordinate, lag in ms) pairs. `((0.0, 0.0),)` is the
one-site protocol. `two_site(ds, dt)` gives the paper's priming and test pulses.

Signals, 1 kHz: `stn_rate` and `gpe_rate`, "spikes/s", the mean over the center third of the cells, which the
paper uses because cells near the ends of the line get other input (§2.1.3). We found no field potential in it.

The seed draws two independent things: the network (coordinates, moved connections, capacitances) and the
trial (starting state, noise, generator spikes). `network_seed` in the config fixes the first, for several
trials on one network (§2.3).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from adapters.interface import (
    Observation,
    PlantCapabilities,
    Pulses,
    SignalSpec,
    StepResult,
    StimCommand,
    StimCommandError,
    StimLimits,
    StimState,
    whole_steps,
)
from adapters.pulses import PulseClock

from .model import Network, stim_profile
from .params import DT_MS, MU_SCALE, PERIOD_S, SIGMA_S
from .wiring import build_wiring

SIGNALS = ("stn_rate", "gpe_rate")
# Our bounds on what a controller may ask for. The paper only uses one pulse (or pair) every 1.7 s.
LIMITS = StimLimits(frequency_hz=(0.1, 200.0), on_off=True)
DEFAULTS = {"network": "N", "n_stn_gpe": 3, "sites": ((0.0, 0.0),), "sigma_s": SIGMA_S, "mu_scale": MU_SCALE,
            "conductances": None, "msn_ramp": "scaled", "u2_off": False, "autapses": False, "network_seed": None,
            "lead_in_ms": 0.0, "dt_ms": DT_MS}


def two_site(ds: float, lag_ms: float) -> tuple[tuple[float, float], ...]:
    """§2.2: a priming pulse at -ds/2, then a test pulse at ds/2 `lag_ms` later."""
    if lag_ms < 0:
        raise ValueError("the test pulse comes after the priming pulse")
    return ((-ds / 2, 0.0), (ds / 2, float(lag_ms)))


def network_rngs(network_seed: int, trial_seed: int):
    """(wiring, capacitance, trial) generators."""
    a, b = np.random.SeedSequence([2023, network_seed]).spawn(2)
    return tuple(np.random.default_rng(x) for x in (a, b, np.random.SeedSequence([1217786, trial_seed])))


class KromerPlant:
    """`KromerPlant({"network": "D", "n_stn_gpe": 3}, seed)`; keys are `DEFAULTS`."""

    def __init__(self, config: dict[str, Any] | None = None, seed: int = 0):
        config = dict(config or {})
        if unknown := set(config) - set(DEFAULTS):
            raise ValueError(f"unknown config keys {sorted(unknown)}")
        self.config = c = {**DEFAULTS, **config}
        if not c["sites"] or any(lag < 0 for _, lag in c["sites"]):
            raise ValueError("sites needs at least one (coordinate, lag in ms) with a lag of 0 or more")
        self.seed = seed
        self._caps = PlantCapabilities(
            stim=LIMITS,
            signals=tuple(SignalSpec(n, "spikes/s", 1000.0, f"{n[:3].upper()} firing rate, center third") for n in SIGNALS),
            min_step_s=1e-3,
            initial_stim=StimState(1.0 / PERIOD_S, 1.0, c["dt_ms"], False))
        self._specs = {s.name: s for s in self._caps.signals}

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        c = self.config
        net_seed = self.seed if c["network_seed"] is None else c["network_seed"]
        wire, cells, trial = network_rngs(net_seed, self.seed)
        self.wiring = build_wiring(c["network"], c["n_stn_gpe"], wire, autapses=c["autapses"])
        self.net = Network(self.wiring, c["n_stn_gpe"], cells, trial, mu_scale=c["mu_scale"],
                           conductances=c["conductances"], msn_ramp=c["msn_ramp"], u2_off=c["u2_off"], dt_ms=c["dt_ms"])
        self._profiles = [stim_profile(self.wiring.s["ctx"], s, c["sigma_s"]) for s, _ in c["sites"]]
        self._center = {p: np.zeros(len(self.wiring.s[p]), dtype=bool) for p in ("stn", "gpe")}
        for p, mask in self._center.items():
            mask[self.wiring.center(p, len(mask) // 3)] = True
        self._stim, self._ms = self._caps.initial_stim, 0
        self._clock, self._due = PulseClock(), []       # the train; (time in ms, site) of pulses still to deliver
        self.spikes: list[dict] = []            # one entry a step: {population: (ms, cell)}, plant clock
        if c["lead_in_ms"]:
            self.net.run(c["lead_in_ms"])
        self._t0 = self.net.t_ms
        return Observation(0.0, 0.0, {n: np.zeros(0) for n in SIGNALS}, self._specs)

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        ms = whole_steps(duration_s, self._caps.min_step_s)
        if ms is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self._stim = self._stim.apply(command)
        t0, t1 = float(self._ms), float(self._ms + ms)
        if not self._stim.on:
            self._due = []                      # a test pulse whose train was switched off never comes
        for t in self._clock.pulses(t0 / 1000.0, t1 / 1000.0, self._stim).times_s * 1000.0:
            self._due += [(t + lag, i) for i, (_, lag) in enumerate(self.config["sites"])]
        now = sorted(x for x in self._due if x[0] < t1 - self.net.dt / 2)
        self._due = [x for x in self._due if x[0] >= t1 - self.net.dt / 2]
        spikes = self.net.run(ms, [(t - t0, self._profiles[i]) for t, i in now])
        spikes = {p: (t - self._t0, i) for p, (t, i) in spikes.items()}
        self.spikes.append(spikes)
        values = {}
        for name in SIGNALS:
            t, i = spikes[name[:3]]
            mask = self._center[name[:3]]
            # a spike stamped exactly on a millisecond belongs to the one that ends there
            b = np.clip(np.ceil(t[mask[i]] - t0 - 1e-6).astype(int) - 1, 0, ms - 1)
            values[name] = np.bincount(b, minlength=ms) / mask.sum() * 1000.0
        self._ms += ms
        n = len(now)
        return StepResult(Observation(t0 / 1000.0, t1 / 1000.0, values, self._specs),
                          Pulses(np.array([t for t, _ in now]) / 1000.0, np.ones(n), np.full(n, self.net.dt)), self._stim)
