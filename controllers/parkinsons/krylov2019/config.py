"""Settings of the controller of Krylov, Dylov & Rosenblum (arXiv 1909.12154v2).

Comments say where in the paper each number is, and which ones are our choice.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Reward:
    """R_n = -alpha2 (X(t_n) - <X_state>_n)^2 - beta |A_n| (Eq. 4 with alpha0 = alpha1 = 0)."""

    alpha2: float
    beta: float

    def __call__(self, state, action):
        """`state` ends with the newest sample, X(t_n); `<X_state>` is its mean over all M."""
        return -self.alpha2 * (state[..., -1] - state.mean(-1)) ** 2 - self.beta * abs(action)


BVDP_REWARD = Reward(alpha2=1.0, beta=2.0)   # Eq. 5
HR_REWARD = Reward(alpha2=2.0, beta=0.01)    # Eq. 6


@dataclass(frozen=True)
class PpoConfig:
    reward: Reward
    total_steps: int = 10_000_000   # III.A; we count one step per pulse
    m: int = 160                    # M, mean-field samples the networks see, one per delta (II.B, III.B)
    hidden: tuple[int, ...] = (64, 64)   # III.A, tanh
    # as listed in III.A
    gamma: float = 0.99
    n_steps: int = 128
    ent_coef: float = 0.01
    learning_rate: float = 0.00025
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    lam: float = 0.95
    nminibatches: int = 4
    noptepochs: int = 4
    cliprange: float = 0.2
    amplitude_max: float = 1.0      # III.A
    # our choices
    adam_eps: float = 1e-5
    clip_value: bool = True         # the critic's change is clipped like the policy's
    log_std_init: float = 0.0       # a Gaussian whose spread doesn't depend on the state
    episode_steps: int | None = None   # pulses per training episode; None = never ends
    # which X the reward sees: "before" = X(t_n), the sample just before the pulse (Eq. 5, 6); "after" = X(t_n+1)
    reward_state: Literal["before", "after"] = "before"

    def __post_init__(self) -> None:
        if self.n_steps % self.nminibatches:
            raise ValueError("n_steps must split evenly into nminibatches")
