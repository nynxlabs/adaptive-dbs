"""The So 2012 network behind the shared `Plant` interface (adapters/README.md).

Signals, one value a step (`step_ms`, 100 by default) unless noted:

- `stn_rate`, `gpe_rate`, `gpi_rate`, "spikes/s": mean over the cells that aren't lesioned.
- `th_errors`, "errors/cell" and `smc_inputs`, "inputs": the paper's thalamic errors (§2.2), and the
  sensorimotor pulses they belong to. The error index over any stretch is
  `sum(th_errors) / sum(smc_inputs)`. An input counts in the step where its 25 ms window closes, so a
  step may have none.
- `stn_syn`, `gpe_syn`, `gpi_syn`, "1", at 1 kHz: the population mean of the synaptic variable S.
  These are our addition, for controllers that read an oscillation.

A controller sets frequency, amplitude, pulse width and on/off. Pulses go into the cells named by
`targets`, a share of each population: `{"stn": 1.0}` is full STN stimulation, `{"stn": 0.38, "gpi": 0.16}`
is STN DBS that also catches passing GPi fibers (§2.3). `lesion` silences shares the same way. Which
cells are hit is drawn from the seed.

One seed draws four independent things: starting state, sensorimotor input, stimulated cells and
lesioned cells. So two runs with the same seed and different stimulation get the same start and input.

`LIMITS` are our own bounds on what a controller may ask for. The paper uses 300 uA/cm2 and 0.3 ms.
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

from .model import Network
from .params import DBS, DT_MS, N_CELLS, POPS, SMC, WINDOW_MS

RATES = ("stn_rate", "gpe_rate", "gpi_rate")
ERRORS, INPUTS = "th_errors", "smc_inputs"
SYNS = ("stn_syn", "gpe_syn", "gpi_syn")
LIMITS = StimLimits(frequency_hz=(1.0, 250.0), amplitude=(0.0, 600.0), amplitude_units="uA/cm2",
                    pulse_width_ms=(0.05, 1.0), on_off=True)
DEFAULTS = {"state": "pd", "n_cells": N_CELLS, "targets": {"stn": 1.0}, "lesion": {}, "step_ms": 100.0,
            "lead_in_ms": 0.0, "dt_ms": DT_MS, "bias": "table5", "kick": "impulse", "wiring": "ring",
            "th_k_fourth": False, "smc_draw": "frequency"}
SMC_DRAWS = ("frequency", "interval")


def count_errors(spikes: tuple[np.ndarray, np.ndarray], onsets_ms: np.ndarray, n_cells: int,
                 t0_ms: float = -np.inf, t1_ms: float = np.inf) -> dict[str, float]:
    """Thalamic errors (§2.2), each summed over cells.

    A window is [onset, onset + 25 ms). `miss`: a window with no spike; `burst`: one with more than one;
    `spurious`: every spike in [t0_ms, t1_ms) outside all windows; `spurious_runs`: the same, but counting
    at most one per cell between two windows. `inputs` is the number of onsets.
    """
    t, c = np.asarray(spikes[0]), np.asarray(spikes[1])
    m = len(onsets_ms)
    k = np.searchsorted(onsets_ms, t + 1e-9, side="right") - 1
    inside = np.zeros(len(t), dtype=bool)
    ok = k >= 0
    inside[ok] = t[ok] - onsets_ms[k[ok]] < WINDOW_MS - 1e-9
    count = np.zeros((m, n_cells), dtype=int)
    np.add.at(count, (k[inside], c[inside]), 1)
    stray = ~inside & (t >= t0_ms) & (t < t1_ms)
    runs = len(np.unique(np.stack([k[stray], c[stray]]), axis=1).T) if stray.any() else 0
    return {"miss": float((count == 0).sum()), "burst": float((count > 1).sum()), "spurious": float(stray.sum()),
            "spurious_runs": float(runs), "inputs": m}


class SmcInput:
    """The sensorimotor pulse train (§2.1): 3.5 uA/cm2 for 5 ms, the instantaneous frequency of each
    interval drawn from a gamma distribution with mean 14 Hz and coefficient of variation 0.2. `draw`
    "interval" draws the interval itself instead. The mean of 1 / f is above 1 / (mean f), so "frequency" gives
    24/25 of 14 pulses a second, 13.44, and "interval" gives 14. The first pulse comes one
    interval after time 0."""

    def __init__(self, rng: np.random.Generator, draw: str = "frequency"):
        if draw not in SMC_DRAWS:
            raise ValueError(f"smc_draw is one of {SMC_DRAWS}")
        self.rng, self.draw = rng, draw
        self.onsets = np.zeros(0)
        self._last = 0.0

    def until(self, t_ms: float) -> np.ndarray:
        """Every onset before `t_ms`."""
        shape = 1.0 / SMC["cv"] ** 2
        while self._last < t_ms:
            x = self.rng.gamma(shape, 1.0 / shape, 256)
            gap = 1000.0 / SMC["rate_hz"] * (x if self.draw == "interval" else 1.0 / x)
            new = self._last + np.cumsum(gap)
            self.onsets, self._last = np.concatenate([self.onsets, new]), float(new[-1])
        return self.onsets[self.onsets < t_ms]

    def current(self, t_ms: np.ndarray) -> np.ndarray:
        on = self.until(float(t_ms[-1]) + 1.0)
        if not len(on):
            return np.zeros(len(t_ms))
        k = np.searchsorted(on, t_ms + 1e-9, side="right") - 1
        return np.where((k >= 0) & (t_ms - on[np.maximum(k, 0)] < SMC["width_ms"] - 1e-9), SMC["amp"], 0.0)


def pick(shares: dict[str, float], n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """`shares` of each population as random cells. The order is drawn for every population, asked for or
    not, so a seed's 40% always contains its 20%."""
    order = {p: rng.permutation(n) for p in POPS[:3]}
    out = {}
    for p, x in shares.items():
        if p not in order:
            raise ValueError(f"population {p!r} is not one of {POPS[:3]}")
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"{p}: a share is between 0 and 1, not {x}")
        out[p] = order[p][:round(x * n)]
    return out


class SoPlant:
    """`SoPlant({"state": "pd", "targets": {"stn": 1.0}}, seed)`; keys are `DEFAULTS`."""

    def __init__(self, config: dict[str, Any] | None = None, seed: int = 0):
        config = dict(config or {})
        if unknown := set(config) - set(DEFAULTS):
            raise ValueError(f"unknown config keys {sorted(unknown)}")
        self.config = c = {**DEFAULTS, **config}
        for k in ("step_ms", "lead_in_ms"):
            if c[k] != int(c[k]) or c[k] < (k == "step_ms"):
                raise ValueError(f"{k} must be a whole number of ms")
        for shares in (c["targets"], c["lesion"]):
            pick(shares, c["n_cells"], np.random.default_rng(0))        # refuse bad shares now, not at reset
        self.seed = seed
        rate = 1000.0 / c["step_ms"]
        self._caps = PlantCapabilities(
            stim=LIMITS,
            signals=(*(SignalSpec(n, "spikes/s", rate, f"mean {n[:3].upper()} firing rate over one step") for n in RATES),
                     SignalSpec(ERRORS, "errors/cell", rate, "thalamic misses, bursts and spurious spikes per cell"),
                     SignalSpec(INPUTS, "inputs", rate, "sensorimotor pulses scored in the step"),
                     *(SignalSpec(n, "1", 1000.0, "population mean synaptic variable") for n in SYNS)),
            min_step_s=c["step_ms"] / 1000.0,
            initial_stim=StimState(DBS["freq_hz"], DBS["amp"], DBS["width_ms"], False))
        self._specs = {s.name: s for s in self._caps.signals}

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        c, n = self.config, self.config["n_cells"]
        start, smc, hit, cut = (np.random.default_rng(s) for s in np.random.SeedSequence(self.seed).spawn(4))
        self.stimulated = pick(c["targets"], n, hit)
        self.lesioned = pick(c["lesion"], n, cut)
        self.net = Network(c["state"], start, n=n, dt_ms=c["dt_ms"], bias=c["bias"], kick=c["kick"],
                           wiring_kind=c["wiring"], th_k_fourth=c["th_k_fourth"], lesion=self.lesioned)
        self._dbs_on = np.zeros((3, n))
        for p, idx in self.stimulated.items():
            self._dbs_on[POPS.index(p), idx] = 1.0
        self.smc = SmcInput(smc, c["smc_draw"])
        self._stim, self._n, self._k0 = self._caps.initial_stim, 0, 0
        self._start, self._pulse = None, (0.0, 0.0)     # first step of the running train; amp and width in progress
        self.spikes: list[dict] = []                    # one entry a step: {population: (ms, cell)}, plant clock
        self._recent = (np.zeros(0), np.zeros(0, dtype=np.int64))
        if c["lead_in_ms"]:
            self._advance(self._caps.initial_stim, c["lead_in_ms"])
            self._k0, self.spikes = self.net.k, []
            self._recent = (self._recent[0] - self._t0, self._recent[1])
        return self._observe(0, [])

    @property
    def _t0(self) -> float:
        """Time 0 of the plant on the network's clock, ms."""
        return self._k0 * self.net.dt

    def onsets(self) -> np.ndarray:
        """Sensorimotor onsets from time 0 until now, on the plant's clock (ms)."""
        on = self.smc.until(self.net.t_ms) - self._t0
        return on[on >= 0]

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n = whole_steps(duration_s, self._caps.min_step_s)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        if problems := self._caps.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        old, self._stim = self._stim, self._stim.apply(command)
        if self._stim.frequency_hz != old.frequency_hz:
            self._start = None
        first, out = self._n, []
        for _ in range(n):
            out.append(self._advance(self._stim, self.config["step_ms"]))
            self._n += 1
        return StepResult(self._observe(first, [o for o, _ in out]), Pulses.concat([p for _, p in out]), self._stim)

    def _advance(self, stim: StimState, ms: float) -> tuple[dict, Pulses]:
        dt, n = self.net.dt, self.config["n_cells"]
        m = round(ms / dt)
        t0 = self.net.t_ms - self._t0
        current, pulses = self._current(stim, m, dt)
        smc = self.smc.current((self.net.k + np.arange(m)) * dt)
        out = self.net.step(smc, current, self._dbs_on)
        t1 = self.net.t_ms - self._t0
        spikes = {p: (t - self._t0, i) for p, (t, i) in out["spikes"].items()}
        self.spikes.append(spikes)
        # score every input whose window closed in (t0, t1], and spikes up to where a window may still be open
        on = self.smc.until(self.net.t_ms) - self._t0
        a, b = t0 - WINDOW_MS, t1 - WINDOW_MS
        self._recent = tuple(np.concatenate([x, y]) for x, y in zip(self._recent, spikes["th"]))
        keep = self._recent[0] >= a
        self._recent = tuple(x[keep] for x in self._recent)
        closed = on[(on > a - WINDOW_MS) & (on <= b)]                       # one window further back, for spikes in [a, b)
        scored = on[(on > a) & (on <= b) & (on >= 0)]
        e = count_errors(self._recent, scored, n)
        s = count_errors(self._recent, np.concatenate([closed, on[on > b]]), n, max(a, 0.0), b)
        alive = self.net.alive.sum(axis=1)
        vals = {f"{p}_rate": [len(spikes[p][0]) / alive[q] / ms * 1000.0 if alive[q] else 0.0]
                for q, p in enumerate(POPS[:3])}
        vals |= {ERRORS: [(e["miss"] + e["burst"] + s["spurious"]) / n], INPUTS: [float(len(scored))]}
        vals |= dict(zip(SYNS, out["syn"]))
        return vals, Pulses((t0 + pulses[0]) / 1000.0, pulses[1], pulses[2])

    def _current(self, stim: StimState, m: int, dt: float):
        """The current at each of `m` steps and the pulses that start in them (offset ms, amp, width).

        The train starts when stimulation is switched on or its frequency changes. A pulse keeps the
        amplitude and width it started with, even across a control step.
        """
        none = (np.zeros(0), np.zeros(0), np.zeros(0))
        out = np.zeros(m)
        if not stim.on:
            self._start = None
            return out, none
        if self._start is None:
            self._start, self._pulse = self.net.k, (0.0, 0.0)
        period, done = 1000.0 / stim.frequency_hz, self.net.k - self._start
        # the step where pulse j starts: the first at or after j * period
        j0 = int(np.floor(done * dt / period)) - 1
        js = np.arange(max(j0, 0), int(np.ceil((done + m) * dt / period)) + 1)
        at = np.ceil(js * period / dt - 1e-6).astype(np.int64) - done
        for a in at[at < 0][-1:]:
            out[: max(a + round(self._pulse[1] / dt), 0)] = self._pulse[0]
        new = at[(at >= 0) & (at < m)]
        width = round(stim.pulse_width_ms / dt)
        for a in new:
            out[a:a + width] = stim.amplitude
        if len(new):
            self._pulse = (stim.amplitude, stim.pulse_width_ms)
        if stim.amplitude == 0:
            return out, none
        return out, (new * dt, np.full(len(new), stim.amplitude), np.full(len(new), stim.pulse_width_ms))

    def _observe(self, first: int, steps: list[dict]) -> Observation:
        dt = self._caps.min_step_s
        values = {n: np.concatenate([np.asarray(s[n], dtype=float) for s in steps]) if steps else np.zeros(0)
                  for n in self._specs}
        return Observation(first * dt, self._n * dt, values, self._specs)
