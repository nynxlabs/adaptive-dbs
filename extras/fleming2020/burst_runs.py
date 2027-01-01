# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Runs of up to 30 s on the original Fleming 2020 circuit (NEURON) while beta comes in bursts, with amplitudes fixed
in advance. Used by the NEURON checks of the burst-timing study (``twin/studies/burst-timing.md``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from adapters.interface import ControllerNeeds, SignalNeed, StimCommand, StimParam
from adapters.scenarios import biswas2024 as bz
from adapters.scenarios.fleming2020_selftuning import run_scenario
from extras.fleming2020.plant import HERE

PERIOD_S, N_CALLS, Z_KOHM, TO_UV = 0.02, 1500, 0.5, 1000.0     # (the plant's beta reading is in mV)
END_MS, DT_MS = 6000.0 + 2020.0 + 30000.0, 0.01                # the model's time at the last call; its step


class Playback:
    """A fixed amplitude for each call. Stateless: the call comes from the observation's time."""

    def __init__(self, amps, label: str):
        self.amps, self.label, self.signal, self.to_uV, self.dt = [float(x) for x in amps], label, "beta_arv", TO_UV, PERIOD_S
        self.needs = ControllerNeeds(signals=(SignalNeed(self.signal, "mV", None),), stim_params=frozenset({StimParam.AMPLITUDE}),
                                     stim_ranges={StimParam.AMPLITUDE: (min(self.amps), max(self.amps))}, amplitude_units="mA",
                                     control_period_s=self.dt)

    def describe(self) -> dict:
        return {"class": "Playback", "label": self.label, "signal": self.signal, "to_uV": self.to_uV, "control_period_s": self.dt,
                "amps_sha256": hashlib.sha256(np.array(self.amps).tobytes()).hexdigest()}

    def reset(self, seed: int) -> None:
        pass

    def act(self, observation) -> StimCommand:
        return StimCommand(amplitude=self.amps[round(observation.t_end_s / self.dt)])

    def save_checkpoint(self, path) -> dict:
        return {"settings": self.describe()}

    def load_checkpoint(self, path, state: dict) -> None:
        if state.get("settings") != self.describe():
            raise ValueError("checkpoint of another pattern")


def burst_schedule(seed: int) -> tuple:
    """The linked model's shipped burst signal for this seed (s mod 10 + 1), as the twin plays it
    (``twin/studies/clinical_bursts.py``; a test holds the two equal): (t_ms, nA) from t = 0."""
    k = seed % 10 + 1
    t, level = (np.loadtxt(HERE / ".upstream" / f"burst_{what}_{k}.txt", delimiter=",") for what in ("times", "level"))
    if t.shape != level.shape or not set(np.unique(level)) <= {-1.0, 0.0} or t[-1] < END_MS:
        raise SystemExit(f"burst signal {k} isn't what this runner expects")
    return tuple(zip([0.0, *t.tolist()], (0.245 + 0.02 * np.concatenate([[0.0], level])).tolist()))


def play(amps, label: str, seed: int, rid: str, out: Path, ss_root, meta: dict):
    """One run of ``len(amps)`` calls under the seed's bursts. Saves every 15 minutes; the same call goes on."""
    from extras.fleming2020.plant import FlemingPlant
    from pawtrace.checkpoint import for_run
    seen = []

    def factory(drive):
        # hang_timeout_s is wall time: a job queue may freeze the model for hours, so the backstop is four days
        seen.append(FlemingPlant(seed, drive, max_duration_s=30.0, ss_root=ss_root, out=out / "model" / rid,
                                 hang_timeout_s=4 * 86400.0, bias_schedule=burst_schedule(seed)))
        return seen[-1]

    r = run_scenario(factory, Playback(amps, label), bz.scenario(30.0, "high"), seed=seed, duration_s=len(amps) * PERIOD_S, out_dir=out,
                     run_id=rid, impedance_mode="current", z0_kohm=Z_KOHM, signal_map={}, to_uV=TO_UV, meta=meta,
                     checkpoints=for_run(default_root=str(out / "checkpoints"), every_s=900.0, keep=2))
    ran = [p for p in seen if p.history]
    history = out / f"{rid}.history.json"      # what the plant saw and played, call by call
    if ran:
        history.write_text(json.dumps(ran[-1].history))
    elif not history.exists():
        raise SystemExit(f"{rid} is finished but its plant history was lost (killed between the two writes): move {rid}.json away and rerun")
    return r


def check_bursts_played(history: Path, seed: int, calls: int = N_CALLS) -> None:
    """The model's own log holds every switch of the signal once, at its step and level, from the steady state to
    the last call."""
    made = [s for h in json.loads(history.read_text()) for s in h["bias_switches"]]
    due = [(t, v) for t, v in burst_schedule(seed) if 0 < t < END_MS - 20.0 * (N_CALLS - calls) - 1.5 * DT_MS]   # (a call reads DT_MS before its time)
    if [(t, v) for t, v, _ in made] != due or any(abs(now - t) > 0.5 * DT_MS for t, _, now in made):
        raise SystemExit(f"{history.stem}: the burst signal wasn't played as scheduled")
