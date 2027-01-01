"""The two networks and the PPO-Clip update (needs torch).

Written from the settings the paper lists and the clipped objective they belong to. Advantage normalization,
value clipping, weight initialization and Adam's epsilon are our choices, from common practice.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .config import PpoConfig

LOG_2PI = math.log(2 * math.pi)


def mlp(n_in: int, hidden: tuple[int, ...], out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip((n_in, *hidden[:-1]), hidden):
        layers += [nn.Linear(a, b), nn.Tanh()]
    layers.append(nn.Linear(hidden[-1], 1))
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, out_gain if i == len(layers) - 1 else math.sqrt(2))
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Separate networks for the mean pulse height and the value, and one log standard deviation."""

    def __init__(self, cfg: PpoConfig):
        super().__init__()
        self.actor = mlp(cfg.m, cfg.hidden, 0.01)
        self.critic = mlp(cfg.m, cfg.hidden, 1.0)
        self.log_std = nn.Parameter(torch.tensor(float(cfg.log_std_init)))

    def forward(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(s).squeeze(-1), self.critic(s).squeeze(-1)


def log_prob(mean: torch.Tensor, log_std: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    return -0.5 * ((a - mean) / log_std.exp()) ** 2 - log_std - 0.5 * LOG_2PI


def gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, last_value: float,
        gamma: float, lam: float) -> np.ndarray:
    """Generalized advantage estimates. `dones[t]`: the episode ended with step t."""
    adv, run, nxt = np.zeros(len(rewards), np.float32), 0.0, last_value
    for t in range(len(rewards) - 1, -1, -1):
        live = 1.0 - dones[t]
        run = rewards[t] + gamma * nxt * live - values[t] + gamma * lam * live * run
        adv[t], nxt = run, values[t]
    return adv


def loss(net: ActorCritic, cfg: PpoConfig, s, a, old_logp, old_value, adv) -> tuple[torch.Tensor, dict]:
    ret = adv + old_value
    adv = (adv - adv.mean()) / (adv.std(correction=0) + 1e-8)
    mean, value = net(s)
    ratio = (log_prob(mean, net.log_std, a) - old_logp).exp()
    policy = -torch.min(ratio * adv, ratio.clamp(1 - cfg.cliprange, 1 + cfg.cliprange) * adv).mean()
    err = (value - ret) ** 2
    if cfg.clip_value:
        clipped = old_value + (value - old_value).clamp(-cfg.cliprange, cfg.cliprange)
        err = torch.max(err, (clipped - ret) ** 2)
    v = 0.5 * err.mean()
    entropy = net.log_std + 0.5 * (LOG_2PI + 1)
    total = policy + cfg.vf_coef * v - cfg.ent_coef * entropy
    return total, {"policy": policy.item(), "value": v.item(), "entropy": entropy.item()}


class Learner:
    def __init__(self, cfg: PpoConfig, seed: int):
        self.cfg = cfg
        torch.manual_seed(seed)
        self.net = ActorCritic(cfg)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps)
        self.rng = np.random.default_rng([seed, 2])
        self.updates = 0

    def update(self, s: np.ndarray, a: np.ndarray, logp: np.ndarray, value: np.ndarray, adv: np.ndarray) -> dict:
        """One rollout: `noptepochs` passes over it in `nminibatches` shuffled parts."""
        cfg, info = self.cfg, {}
        data = [torch.as_tensor(np.asarray(v, np.float32)) for v in (s, a, logp, value, adv)]
        for _ in range(cfg.noptepochs):
            for part in np.split(self.rng.permutation(len(a)), cfg.nminibatches):
                idx = torch.as_tensor(part)
                total, info = loss(self.net, cfg, *(d[idx] for d in data))
                self.opt.zero_grad()
                total.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.opt.step()
        self.updates += 1
        return info
