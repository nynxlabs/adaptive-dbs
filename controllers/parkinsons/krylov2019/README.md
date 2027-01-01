# controllers/parkinsons/krylov2019

> **in progress. a difference here may well be ours, not the paper's.**

A controller that learns how strong each stimulation pulse should be, from Krylov, Dylov & Rosenblum (Chaos 30:033126, 2020,
[doi](https://doi.org/10.1063/1.5128909)). We read the arXiv copy, [1909.12154v2](https://arxiv.org/abs/1909.12154v2), for facts only. The words
and code here are ours.

**State: it runs, and no training has been run**, so there are no scores to show. We've only run it for a few thousand pulses at a time, on
made-up settings, to test the code and its speed. It runs on [the paper's own circuit](../../../plants/parkinsons/krylov2019/README.md), whose page has the scores so
far and why we stopped before training.

## How it works

Before every pulse it reads the last 160 samples of the population's average activity `X`, and sets the height `A` of the pulse, from -1 to 1.
It learns with proximal policy optimization (PPO), a kind of reinforcement learning. The reward is highest when `X` stays near its own recent
average `<X>` and the pulses are small:

```
Bonhoeffer-van der Pol    R = -(X - <X>)^2 - 2 |A|
Hindmarsh-Rose            R = -2 (X - <X>)^2 - 0.01 |A|
```

| Module | Holds | Needs torch |
| --- | --- | --- |
| `config.py` | the rewards, the paper's PPO settings, and our choices | no |
| `ppo.py` | the two networks (two layers of 64 units each) and the update | yes |
| `controller.py` | `PpoPulseController`, on the shared interface | yes |

[`adapters/krylov2019.py`](../../../adapters/krylov2019.py) trains it on its circuit and plays the paper's protocol.
[`adapters/krylov2019_jax.py`](../../../adapters/krylov2019_jax.py) is the same training in JAX, for many trainings at once. The tests compare the two.

## Try it

A toy training that takes seconds. The sizes and times are made up, so what it learns says nothing about the paper. It needs torch (`uv sync`
brings it):

```python
from dataclasses import replace

from adapters.krylov2019 import SETTINGS, Protocol, measures, play, train

paper = SETTINGS["bvdp-rect-0.03"]
toy = replace(paper, ensemble=replace(paper.ensemble, n=20), protocol=Protocol(on=50, steady=60, off=100, end=120, before=25))
cfg = toy.ppo(total_steps=1280)                # the paper trains for 10 million
learner = train(toy, cfg, seed=0).learner
print(measures(toy, play(toy, cfg, learner, seed=0)))
```

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| how a training is divided into episodes | each one is a new start of the same population, some time alone, then as many pulses as in the paper's runs |
| what one training step is | one pulse |
| how many populations train one controller at once | one |
| how the height is drawn | from a bell curve whose width is learned and doesn't depend on the state, and cut off at the limits |
| the rest of PPO: how advantages are scaled, limits on the critic's change, starting weights, Adam's epsilon | common practice: scaled per batch, limited like the policy's, orthogonal, 1e-5 |
| whether the 16 repeats are 16 trainings | yes, each with its own population |
| whether heights are drawn or fixed once it's trained | drawn; `sample=False` plays the middle of the curve |

We cut heights off at -1 and 1, in training and in test runs (`amplitude_max` here, `amplitude_limit` on the circuit). The reward uses `X` just before the pulse. `reward_state="after"` uses it just before the next one.

Tests: `tests/test_krylov2019_rl.py`, on made-up settings. They check the code, not the paper's results.

## Patents

The application [US 2023/0191130](https://patents.google.com/patent/US20230191130A1) (Purdue University) describes reading neural activity,
building a statistical model from it, and choosing the next stimulation with it. Ours learns a policy from a reward instead.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
