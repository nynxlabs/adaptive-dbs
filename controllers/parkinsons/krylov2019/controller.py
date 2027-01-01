"""The learner on the shared `Controller` interface (needs torch).

At each pulse time t_n it reads the last M samples of the mean field, draws the pulse height A_n from
the policy and, when training, stores the step and updates both networks after every `n_steps` pulses.
The plant's spin-up has to be handed over first (`observe`), so that the window is full at t = 0.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

from .config import PpoConfig
from .ppo import Learner, gae


class PpoPulseController:
    def __init__(self, cfg: PpoConfig, *, signal: str, rate_hz: float, control_period_s: float,
                 train: bool, sample: bool = True, learner: Learner | None = None):
        """`sample=False` plays the policy's mean instead of drawing from it."""
        if train and not sample:
            raise ValueError("training draws from the policy")
        self.cfg, self.signal, self.train, self.sample = cfg, signal, train, sample
        lim = cfg.amplitude_max
        self.needs = ControllerNeeds(
            signals=(SignalNeed(signal, "1", min_rate_hz=rate_hz),),
            stim_params=frozenset({StimParam.AMPLITUDE, StimParam.ON}),
            stim_ranges={StimParam.AMPLITUDE: (-lim, lim)},
            amplitude_units="1",
            control_period_s=control_period_s,
        )
        self.learner = learner
        self.steps = 0                      # pulses since construction
        self.info: dict = {}                # the last update's losses
        self.reward_sum = 0.0
        self._cached_at = -1

    # -- episode state

    def reset(self, seed: int) -> None:
        """New episode or run. The networks are built on the first call, from its seed, and kept."""
        if self.learner is None:
            self.learner = Learner(self.cfg, seed)
        if not hasattr(self, "rng"):
            self.rng = np.random.default_rng([seed, 3])
            c = self.cfg
            self._s = np.zeros((c.n_steps, c.m), np.float32)
            self._a, self._logp, self._v, self._r, self._done = np.zeros((5, c.n_steps), np.float32)
            self._k = 0
        self.window = np.zeros(self.cfg.m)
        self._seen = 0
        self._pending = False

    def observe(self, observation: Observation) -> None:
        """Take in samples without acting, e.g. the plant's spin-up."""
        x, m = observation.values[self.signal], self.cfg.m
        n = min(len(x), m)
        if n:
            self.window = np.concatenate([self.window[n:], x[-n:]])
            self._seen += n

    # -- the networks, evaluated in numpy: for one state that is much faster than torch

    def _weights(self) -> None:
        if self._cached_at != self.learner.updates:
            net = self.learner.net
            self._nets = [[(q.weight.detach().numpy(), q.bias.detach().numpy()) for q in part if hasattr(q, "weight")]
                          for part in (net.actor, net.critic)]
            self._log_std = float(net.log_std.detach())
            self._cached_at = self.learner.updates

    def _evaluate(self, s: np.ndarray) -> tuple[float, float]:
        out = []
        for layers in self._nets:
            h = s
            for w, b in layers[:-1]:
                h = np.tanh(w @ h + b)
            out.append(float((layers[-1][0] @ h + layers[-1][1])[0]))
        return out[0], out[1]

    # -- Controller protocol

    def act(self, observation: Observation) -> StimCommand:
        self.observe(observation)
        if self._seen < self.cfg.m:
            raise RuntimeError(f"needs {self.cfg.m} samples of the mean field before the first pulse, "
                               f"has {self._seen}: hand over the plant's spin-up with observe()")
        s = self.window.astype(np.float32)
        self._weights()
        mean, value = self._evaluate(s)
        if self._pending:
            self._finish(s, value, done=False)
            self._weights()                  # the update may just have changed them
            mean, value = self._evaluate(s)
        a = mean
        if self.sample:
            noise = self.rng.standard_normal()
            a += math.exp(self._log_std) * noise
        lim = self.cfg.amplitude_max
        given = min(max(a, -lim), lim)
        self.steps += 1
        if self.train:
            k = self._k
            self._s[k], self._a[k], self._v[k] = s, a, value
            self._logp[k] = -0.5 * noise**2 - self._log_std - 0.5 * math.log(2 * math.pi)
            self._given = given
            self._pending = True
        return StimCommand(amplitude=given, on=True)

    def end(self, observation: Observation) -> None:
        """The episode is over: store its last step."""
        if self._pending:
            self.observe(observation)
            self._finish(self.window.astype(np.float32), 0.0, done=True)

    def _finish(self, s_next: np.ndarray, next_value: float, done: bool) -> None:
        k, c = self._k, self.cfg
        r = float(c.reward(self._s[k] if c.reward_state == "before" else s_next, self._given))
        self.reward_sum += r
        self._r[k], self._done[k] = r, done
        self._pending = False
        self._k += 1
        if self._k == c.n_steps:
            adv = gae(self._r, self._v, self._done, next_value, c.gamma, c.lam)
            self.info = self.learner.update(self._s, self._a, self._logp, self._v, adv)
            self._k = 0
