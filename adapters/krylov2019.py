"""Train and play the PPO pulse controller on the coupled ensembles (Krylov, Dylov & Rosenblum 2019).

`train` runs one plant and one learner in one process. `play` runs a trained policy as the paper does:
an unstimulated stretch, stimulation, then an unstimulated stretch. adapters/krylov2019_jax.py trains
many repeats at once with JAX, on a GPU or a CPU.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from adapters.interface import StimCommand
from controllers.parkinsons.krylov2019 import BVDP_REWARD, HR_REWARD, PpoConfig, Reward
from plants.parkinsons.krylov2019 import (
    BVDP, BVDP_BALANCED, BVDP_RECT, HR, HR_BALANCED, HR_RECT, SIGNAL_X, EnsembleParams, EnsemblePlant, PlantConfig,
    PulseShape,
)


@dataclass(frozen=True)
class Protocol:
    """Model times of the paper's runs (III.B, III.C): stimulation starts at `on`, the suppressed state counts
    from `steady`, stimulation stops at `off`, the run ends at `end`. `before` is where the unstimulated window
    starts (our choice)."""

    on: float
    steady: float
    off: float
    end: float
    before: float


@dataclass(frozen=True)
class Setting:
    ensemble: EnsembleParams
    pulse: PulseShape
    reward: Reward
    protocol: Protocol

    @property
    def episode_steps(self) -> int:
        """Pulses from `on` to `off`: also the length of a training episode (our choice)."""
        return int((self.protocol.off - self.protocol.on) / (self.pulse.interval * self.ensemble.dt) + 1e-9)

    def plant(self, seed: int) -> EnsemblePlant:
        return EnsemblePlant(PlantConfig(ensemble=self.ensemble, pulse=self.pulse, spinup=self.protocol.on), seed)

    def ppo(self, **changes) -> PpoConfig:
        return PpoConfig(**{"reward": self.reward, "episode_steps": self.episode_steps, **changes})


BVDP_PROTOCOL = Protocol(on=1000, steady=1200, off=4000, end=6000, before=500)
HR_PROTOCOL = Protocol(on=500, steady=700, off=2000, end=2500, before=250)


def bvdp(eps: float, pulse: PulseShape) -> Setting:
    return Setting(replace(BVDP, eps=eps), pulse, BVDP_REWARD, BVDP_PROTOCOL)


SETTINGS = {
    "bvdp-rect-0.03": bvdp(0.03, BVDP_RECT),            # Fig. 4a
    "bvdp-rect-0.02": bvdp(0.02, BVDP_RECT),            # Fig. 4b
    "bvdp-balanced-0.03": bvdp(0.03, BVDP_BALANCED),    # Fig. 5a
    "bvdp-balanced-0.02": bvdp(0.02, BVDP_BALANCED),    # Fig. 5b
    "hr-rect": Setting(HR, HR_RECT, HR_REWARD, HR_PROTOCOL),            # Fig. 6, 7
    "hr-balanced": Setting(HR, HR_BALANCED, HR_REWARD, HR_PROTOCOL),    # III.B
}


def speed_setting(name: str) -> Setting:
    """`name` with a made-up coupling: the same work per pulse, and nothing that could pass for a result."""
    s = SETTINGS[name]
    return replace(s, ensemble=replace(s.ensemble, eps=0.123))


def controller(setting: Setting, cfg: PpoConfig, **kw):
    from controllers.parkinsons.krylov2019.controller import PpoPulseController

    dt = setting.ensemble.dt
    return PpoPulseController(cfg, signal=SIGNAL_X, rate_hz=1.0 / dt, control_period_s=setting.pulse.interval * dt, **kw)


def train(setting: Setting, cfg: PpoConfig, seed: int, progress: Callable[[int, object], None] | None = None):
    """`cfg.total_steps` pulses on one ensemble; every episode starts from a new state.
    Returns the controller. `progress(pulses, controller)` is called at the end of each episode."""
    plant, ctl = setting.plant(seed), controller(setting, cfg, train=True)
    period, left = ctl.needs.control_period_s, cfg.total_steps
    obs = plant.reset()
    while left:
        ctl.reset(seed)
        n = min(left, cfg.episode_steps or left)
        for _ in range(n):
            obs = plant.step(period, ctl.act(obs)).observation
        ctl.end(obs)
        left -= n
        if progress:
            progress(cfg.total_steps - left, ctl)
        if left:
            obs = plant.restart()
    return ctl


def play(setting: Setting, cfg: PpoConfig, learner, seed: int, sample: bool = True) -> dict[str, np.ndarray]:
    """The paper's protocol on the ensemble of `seed` (the one the policy was trained on, from a new
    start). Returns X at every step from t = 0 and the pulse heights."""
    plant, ctl = setting.plant(seed), controller(setting, cfg, train=False, sample=sample, learner=learner)
    period = ctl.needs.control_period_s
    ctl.reset(seed)
    ctl.rng = np.random.default_rng([seed, 4])
    obs = plant.restart(seed=0)       # a start no training episode had
    x, a = [obs.values[SIGNAL_X]], []
    for _ in range(setting.episode_steps):
        cmd = ctl.act(obs)
        obs = plant.step(period, cmd).observation
        x.append(obs.values[SIGNAL_X])
        a.append(cmd.amplitude)
    rest = int((setting.protocol.end - setting.protocol.off) / period + 1e-9)
    x.append(plant.step(rest * period, StimCommand(on=False)).observation.values[SIGNAL_X])
    return {"x": np.concatenate(x), "a": np.array(a)}


def measures(setting: Setting, run: dict[str, np.ndarray]) -> dict[str, float]:
    """The paper's measures, for one run."""
    from plants.parkinsons.krylov2019 import analysis as an

    p, dt = setting.protocol, setting.ensemble.dt
    x, a = run["x"], run["a"]
    before = x[round(p.before / dt):round(p.on / dt)]
    during = x[round(p.steady / dt):round(p.off / dt)]
    late = a[int((p.steady - p.on) / (dt * setting.pulse.interval)):]
    return {"S": an.suppression(before, during), "X0": float(during.mean()),
            "std_before": float(before.std()), "std_during": float(during.std()),
            "amplitude": float(np.abs(late).mean()), "energy": an.energy(late, setting.pulse.interval),
            "at_limit": float((np.abs(late) >= 1.0).mean())}


def speed(name: str, pulses: int = 2560) -> dict:
    """Wall time of one training run on this machine, from `pulses` pulses of it (one CPU thread)."""
    import time

    import torch

    torch.set_num_threads(1)
    setting = speed_setting(name)
    cfg = setting.ppo(total_steps=pulses)
    train(setting, setting.ppo(total_steps=256), 0)          # compile first
    t0 = time.perf_counter()
    plant = setting.plant(0)                                  # its constructor runs one spin-up
    t1 = time.perf_counter()
    ctl, obs = controller(setting, cfg, train=True), plant.reset()
    ctl.reset(0)
    t2 = time.perf_counter()
    for _ in range(pulses):
        obs = plant.step(ctl.needs.control_period_s, ctl.act(obs)).observation
    t3 = time.perf_counter()
    plant.ensemble.advance(np.zeros(pulses * setting.pulse.interval))
    t4 = time.perf_counter()
    full = PpoConfig(reward=cfg.reward).total_steps
    hours = (full * (t3 - t2) / pulses + full / setting.episode_steps * (t1 - t0)) / 3600
    return {"setting": name, "device": "cpu, 1 thread", "us_per_pulse": 1e6 * (t3 - t2) / pulses,
            "us_per_pulse_ensemble": 1e6 * (t4 - t3) / pulses, "spin_up_s": t1 - t0, "hours_per_run": hours}


if __name__ == "__main__":
    import json
    import sys

    for _name in sys.argv[1:] or SETTINGS:
        print(json.dumps(speed(_name)), flush=True)
