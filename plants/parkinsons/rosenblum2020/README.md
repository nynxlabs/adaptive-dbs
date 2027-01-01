# plants/parkinsons/rosenblum2020

> **in progress. a difference here may well be ours, not the paper's.**

Two groups of oscillators that fall into step because each one feels the average of all of them, from Rosenblum, "Controlling collective
synchrony in oscillatory ensembles by precisely timed pulses" (2020, Chaos 30:093131, read from the author's posting,
[arXiv:2006.14355v2](https://arxiv.org/abs/2006.14355v2)). One has 1,000 Bonhoeffer-van der Pol oscillators, each with a steady cycle. The other has
5,000 Roessler oscillators, which are chaotic. The paper asks whether a few well-timed pulses per cycle can break up the shared rhythm.

**State: being checked.** This is how far we got going off the paper alone. We haven't looked for or opened any code for it. The arXiv license
doesn't let us reuse the paper's text or figures, so everything here is in our own words.

It's a general model of a rhythm that comes from synchrony, with Parkinson's as the motivation. Nothing in it is fitted to the
basal ganglia.

## Scores so far

**28 of 32 checks pass.** We wrote the checks down before the first run on the paper's settings, from statements in its text and captions. None of
them uses a value read from a plot, and the limits are ours.

S is how many times weaker the pulses make the rhythm: the standard deviation of the average x without pulses, over the one with pulses. An S of 1
means no effect. Ours is the median over 10 random sets of oscillators (5 for the chaotic ones), with the lowest and highest. theta0 is the point in the
cycle, in radians, that the controller settles on (averaged as an angle), and eps its feedback strength. psi is the direction the pulses push in.

**The main results** (6 of 6 pass). The controller starts at theta0 = 0 and tunes itself. S has to be within 30% of the paper's value, and theta0
within the width of the firing window (0.25, or 0.126 for the chaotic ones).

| Oscillators | S, paper | S, ours | theta0, paper | theta0, ours |
| --- | --- | --- | --- | --- |
| steady, psi = -π/4 | 52.6 | 52.0 (45.1 to 59.2) | 5.03 | 5.07 |
| steady, psi = π/4 | 37.7 | 38.6 (33.2 to 45.7) | 1.56 | 1.55 |
| chaotic, psi = π/4 | 33.5 | 35.1 (30.2 to 43.3) | 0.47 | 0.40 |

**The rest of the steady ones** (4 of 5 pass).

| Check | Paper | Ours | |
| --- | --- | --- | --- |
| period without pulses, within 2% | about 32.5 | 32.4 | passes |
| average x with the oscillators unconnected, within 0.02 | about -0.27 | -0.257 | passes |
| average y, the same | about 0.55 | 0.554 | passes |
| fixed settings (theta0 = 0, eps = -0.05): S at least 5, our limit | suppresses the rhythm | 1.27 (1.20 to 1.42) | **fails** |
| fixed settings: pulses in a row | 3, sometimes 4 | 3 | passes |

**The rest of the chaotic ones** (7 of 10 pass).

| Check | Paper | Ours | |
| --- | --- | --- | --- |
| rhythm at coupling 0.03 over the one at 0.1: at most 0.2, our limit | the rhythm starts at about 0.05 | 0.028 | passes |
| eps, within 20% | about -0.55 | -0.565 | passes |
| pulses per cycle | 2 | 2 | passes |
| phase estimate tuned up to 15% off: lowest S of five, within 30% | about 25 or more | 28.1 | passes |
| coupling 0.2, k4 = 5: S at most 2, our limit | no suppression | 0.99 | passes |
| the same, with twice the strength limit | no suppression | 1.01 | passes |
| coupling 0.2, k4 = 0.5: S within 30% | about 11 | 1.01 (1.00 to 1.01) | **fails** |
| the same run: eps within 20% | -1.5 | -4.48 | **fails** |
| coupling 0.2, eps from -1: S at least 5, our limit | suppresses the rhythm | 1.01 (1.00 to 1.01) | **fails** |
| the same run: eps within 20% | about 1 in size | -1.09 | passes |

**Nine pulse shapes** (11 of 11 pass), on the steady oscillators. In shapes 4 to 9 a long, weak pulse of the opposite sign follows, so no net charge
is left behind.

| Shape | S, paper | S, ours |
| --- | --- | --- |
| 1: three plain pulses in a row | | 52.0 (45.1 to 59.2) |
| 2: two | | 42.5 (34.5 to 48.3) |
| 3: one | | 30.6 (26.5 to 35.9) |
| 4: one narrow pulse, opposite pulse right after it | about 1 | 1.02 (0.99 to 1.02) |
| 5: the same, after a pause of 2 | about 1 | 1.02 (0.97 to 7.00) |
| 6: the same, after a pause of 6 | about 40 | 31.9 (22.1 to 39.5) |
| 7: two narrow pulses, a pause of 6 | | 29.3 (8.9 to 42.7) |
| 8: three narrow pulses, a pause of 6 | about 52 | 41.9 (18.2 to 49.7) |
| 9: as 8, once per cycle | suppresses the rhythm | 28.7 (22.3 to 41.3) |

Five checks look at S (at most 2 for shapes 4 and 5, within 30% for 6 and 8, at least 5 for 9), three count the pulses in shapes 1 to 3, and three
compare shapes with each other (1 above 2, 2 above 3, 8 above 6).

How to read them:

- **Three of the four misses are one thing.** With coupling 0.2, our pulses don't weaken the rhythm. They stay at their strength limit to
  the end of the run. We're still looking for why.
- **With the fixed settings** our rhythm gets a little weaker and stays there. We're still looking into that one too.
- **In both places, a change of ours brought S much closer,** in a trial on one set of oscillators. Those trials left the paper's settings, so they
  aren't scored and nothing above uses them. For coupling 0.2, that S is only an estimate.
- **Shapes 6 and 8 pass, but both come out about 20% low.** The panel rests on two choices of ours: the push direction, and how the opposite pulse grows with
  more narrow ones. We tried the other option for each, once. Pushing along +π/4 passes 10 of 11, and a stronger opposite pulse instead of a longer
  one 11 of 11. Neither is clearly closer, and the scores above stay the first ones.
- **Three passes at coupling 0.2 say little.** Our pulses never weaken the rhythm there, so the two checks for no suppression would pass
  anyway, and the last one reads eps from a run where the pulses don't work.
- **We haven't checked our time step** by halving it.

**The runs:** December 26, 2026, in double precision, on random sets 100 to 109 (100 to 104 for the chaotic ones). Since then nothing in the
code they use has changed that affects the numbers. To repeat them, in about an hour and a half of processor time (`RL_DBS_WORKERS` sets how
many run at once):

```bash
RL_DBS_WORKERS=4 uv run python -c "
from adapters import rosenblum2020_panels as p
if __name__ == '__main__':
    base = dict(gap='end', halvings=0)
    for panel, more in ((p.bvp, {}), (p.charge, dict(psi_sign=-1, balance='longer')), (p.rossler, {})):
        t = panel(base | more, seed=1)['features']
        print(*zip(t['x'], t['y']), sep='\n')"
```

## Try it

The controller on the steady oscillators, with the paper's settings:

```python
import math
from adapters.interface import SignalNeed
from adapters.pairing import Adapter
from controllers.parkinsons.rosenblum2020 import Adaptation, VulnerablePhaseConfig, VulnerablePhaseController, rectangular
from plants.parkinsons.rosenblum2020 import MEAN_X, UNITS, EnsembleConfig, RosenblumPlant

w = 2 * math.pi / 32.5
config = VulnerablePhaseConfig(omega0=w, alpha=0.3 * w, mu=500.0, theta0=0.0, eps=0.0, tolerance=0.08 * math.pi, a_max=0.2,
                               start_s=1000.0, adapt=Adaptation(0.025, 500.0, 0.01, 5.0, stop_fraction=0.2, baseline_s=500.0))
controller = VulnerablePhaseController(config, rectangular(0.2, 1.0, 0.05), signal=SignalNeed(MEAN_X, UNITS),
                                       amplitude_units=UNITS, control_period_s=0.05)
trace = Adapter(controller, RosenblumPlant(EnsembleConfig.bvp(psi=math.pi / 4), max_amplitude=0.2)).run(3000.0, seed=0)
print(controller.theta0, controller.eps)
```

The model has no units. One unit of its time is one second in the interface, so nothing here is a real frequency.

**Pulses here have a sign.** [`adapters/metrics.py`](../../../adapters/metrics.py) counts only positive strengths as stimulation, so its time on and mean
amplitude leave out the negative half of these pulses. Energy counts both. For pulse numbers and strengths, use the plant's `Pulses` or the
controller's `fired`.

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| integration method and step | Runge-Kutta 4, fixed steps of 0.05 (steady) and 0.02 (chaotic) |
| starting state | uniform at random: x in [-2, 2] and y in [-0.5, 1.5]; for the chaotic ones x and y in [-5, 5], z in [0, 0.1] |
| how many random sets of oscillators | 10, or 5 for the chaotic ones |
| length of a run, and the stretch behind S | 10,000 time units, with pulses from 1,000; S over the last 2,000, against the same oscillators left alone |
| with coupling 0.2: where eps starts when k4 is 0.5, and the strength limit when eps starts at -1 | -0.5, and 4 |
| push direction for the nine shapes | -π/4 |
| whether the opposite pulse gets longer or stronger after two or three narrow ones | longer |
| which side shape 9 fires on | at theta0 |

The choices inside the controller are on [its page](../../../controllers/parkinsons/rosenblum2020/README.md). The largest pulse the circuit accepts has no
default: in the paper that limit belongs to the controller.

**Not here:** the paper's section on making a rhythm stronger, because we didn't find all its settings. Its figures on S against theta0 and against pulse
width aren't compared either: we found no numbers for them in the text.

## Files

| File | Holds |
| --- | --- |
| `params.py` | every constant with its place in the paper, and our own numerics |
| `ensemble.py` | both models and their integrator, compiled with numba |
| `controlled.py` | `RosenblumPlant`, either group behind the shared `Plant` interface: signals `mean_x` and `mean_y` |

[`adapters/rosenblum2020_panels.py`](../../../adapters/rosenblum2020_panels.py) runs the comparisons. Tests: `test_rosenblum2020.py` here, and
`test_rosenblum2020_controller.py` and `test_rosenblum2020_panels.py` in `tests/`. They check the code, not the paper's results.
