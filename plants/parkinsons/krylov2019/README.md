# plants/parkinsons/krylov2019

> **in progress. a difference here may well be ours, not the paper's.**

Many simple oscillators that pull each other into step, in two kinds: 1,000 that spike regularly, or 5,000 that fire in bursts. The paper
trains a controller to quiet their shared rhythm with small pulses. From Krylov, Dylov & Rosenblum, "Reinforcement learning for suppression
of collective activity in oscillatory ensembles" (Chaos 30:033126, 2020, [doi](https://doi.org/10.1063/1.5128909)). We read the arXiv copy,
[1909.12154v2](https://arxiv.org/abs/1909.12154v2), for facts only. The words, code and scores here are ours.

**State: being checked.** 5 of our 20 checks pass so far, one was missed, and the other 14 haven't been run. They're about the trained
controller, and **no training has been run**. Everything here is written from the paper, and this is how far we got. The authors offer
their code on request; we haven't asked for it or seen it.

It's a general model of a population in step, not a basal ganglia circuit: Parkinson's is the paper's motivation.

## What it is

Every unit is an oscillator with its own constant input `I`, and feels the average `X` of all the units' `x`, times a coupling `eps`. The
stimulation `C` is the same for all of them:

```
Bonhoeffer-van der Pol    x' = x - x^3/3 - y + I + eps X + C       y' = 0.1 (x - 0.8 y + 0.7)
Hindmarsh-Rose            x' = 3x^2 - x^3 + y - z + I + eps X + C  y' = 1 - 5x^2 - y   z' = 0.006 [4 (x + 1.56) - z]
```

| | Bonhoeffer-van der Pol | Hindmarsh-Rose |
| --- | --- | --- |
| how the units fire | regularly | in bursts |
| units | 1,000 | 5,000 |
| inputs `I`, mean and SD | 0.6, 0.1 | 3, 0.02 |
| coupling `eps` | 0.03, or 0.02 for a less regular rhythm | 0.2 |
| time step | 0.2 | 0.1 |
| plain pulses: length, and time between starts, in steps | 1, 5 | 1, 5 |
| charge-balanced pulses: length of each part, and time between starts, in steps | 1 + 2, 2 | 1 + 5, 8 |

There are no units: on the shared interface, one second stands for one unit of the model's time.

## Try it

```python
from adapters.interface import StimCommand
from plants.parkinsons.krylov2019 import SIGNAL_X, EnsemblePlant
from plants.parkinsons.krylov2019.analysis import period_steps

plant = EnsemblePlant(seed=0)                         # 1,000 regular units, eps = 0.03
rest = plant.reset().values[SIGNAL_X]                 # the 1,000 time units before the first pulse
print(period_steps(rest[2500:]), rest[2500:].std())   # the rhythm's period, in steps of 0.2, and its size

pulse = StimCommand(amplitude=0.1, on=True)
result = plant.step(100.0, pulse)                     # a pulse of height 0.1 every 5 steps
print(result.observation.values[SIGNAL_X].mean(), len(result.pulses))
```

A controller sets the height of each pulse, from -1 to 1, and reads `mean_field_x`. One step is one pulse interval. Pulse heights have no
units here, so energies can't be compared with other circuits'. The paper's controller is in
[`controllers/parkinsons/krylov2019/`](../../../controllers/parkinsons/krylov2019/README.md).

## Scores so far

We wrote the checks down before any scored run, from numbers and statements in the paper's text. None comes from reading a plot. How close is
close enough was our choice.

| Runs | Checks passed |
| --- | --- |
| both populations without stimulation | 5 of 6 |
| the trained controller on the regular units, plain pulses, `eps` = 0.03 | not run (3 checks) |
| the same with `eps` = 0.02, and with charge-balanced pulses | not run (7 checks) |
| the trained controller on the bursting units, plain pulses | not run (2 checks) |
| the same with charge-balanced pulses | not run (2 checks) |
| **All** | **5 of 20** |

**Without stimulation.** All six checks are on the regular units:

| What | Paper | Ours | We allow | Check |
| --- | --- | --- | --- | --- |
| average of `x` below the coupling where the rhythm starts | about -0.27 | -0.256 | 0.01 either way | missed |
| average of `y`, the same | about 0.55 | 0.555 | 0.02 either way | passed |
| period at `eps` = 0.03, in steps | 160 | 162 | 5% either way | passed |
| how much the peaks' heights vary, `eps` = 0.02 against 0.03 | more at 0.02 | 51 times as much | at least 2 times | passed |
| size of the rhythm (SD of `X`) at `eps` = 0, 0.02, 0.03 and 0.05 | grows | 0.04, 0.45, 1.10, 1.29 | in that order | passed |
| how the SD of `X` falls with the number of units, as a power | -0.5 | -0.45 | 0.15 either way | passed |

- **The miss:** we're off by 0.014 and allow 0.01. We ran it with no coupling at all. We haven't tried a weak coupling, or other ways to take the
  average.
- **The period says little.** We'd already seen about 160 steps in a small test of our code with 20 units, before we wrote the check down.
- **We stopped there.** Our plan said to train nothing if one of the averages missed, so the other 14 checks wait.

**The runs:** December 26, 2026, in double precision, 33 seconds on one processor thread. Each number is the average of three populations
(seeds 551 to 553), run for 5,000 time units after 1,000 we leave out. The last row uses eight (551 to 558) at each of three sizes: 250, 1,000 and 4,000.
Since then only comments, names, file locations and one random stream have changed in the code. That stream picks the start of a trained
controller's test run, so it isn't used here.

```python
from adapters.krylov2019_panels import unstimulated

table = unstimulated({"ensembles": 3, "spinup": 1000.0, "duration": 5000.0, "bvdp_eps": [0.0, 0.02, 0.03, 0.05],
                      "hr_eps": [0.0, 0.2], "sizes": [250, 1000, 4000], "size_ensembles": 8}, seed=551)["features"]
print(dict(zip(table["x"], table["y"])))
```

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| where the units start | at random, each on its own, over ranges of ours (`model.initial_state`) |
| the order of the Runge-Kutta solver | fourth |
| which stretch counts as "before stimulation" | the second half of it |

Two more choices: where one charge-balanced pulse runs into the next, we add them up, and we read the times in the paper's figures as the model's time, not
as steps.

## You could help by

- running the first check at a few weak couplings, to see how the average moves;
- checking a short training with us before the long ones. We estimate about 74 processor hours for all 96 trainings (16 for each of six settings),
  worked out from short timing runs.

## Files

| File | Holds |
| --- | --- |
| `params.py` | the constants and pulse shapes, and where each one is in the paper |
| `model.py` | `Ensemble`, the simulation (numba) |
| `controlled.py` | `EnsemblePlant`, the shared `Plant` interface |
| `analysis.py` | the measures: period, how much the cycles differ, how much the rhythm shrinks, energy |

[`adapters/krylov2019_panels.py`](../../../adapters/krylov2019_panels.py) runs the comparisons. Tests: `test_krylov2019.py` here,
`tests/test_krylov2019_rl.py` and `tests/test_krylov2019_panels.py`. They check the code, not the paper's results.
