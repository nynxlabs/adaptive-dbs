# What do controllers with fixed settings do when beta changes?

> **in progress. a difference here may well be ours, not the paper's.**

**This is our own study, not a replication of a paper.** We took published controllers as we rebuilt them, changed the beta level of the Fleming 2020 circuit during the run, and touched no setting. Neither controller paper
ran this test, so there's nothing to match. Everything here is about our rebuilds in this simulation. It says nothing about anyone's device or about patients.

**The comparison isn't complete.** One more controller was run and isn't shown yet. So please don't read this page as a ranking.

**Mind the band.** Beta is the circuit's own reading, 21–29 Hz. When we lower the circuit's drive, its beta peak also moves from about 26 to about 20 Hz, partly out of that band. So part of the "fall" below is beta leaving the
band, not getting weaker. We didn't keep the LFP of these runs, so we can't read a wider band. In [another study](clinical-rules.md#beta-that-changes-slowly) the wider band changed the answer.

## The controllers

| | What it does here |
| --- | --- |
| **On-off LIF** ([Biswas & An 2024](../../../../controllers/parkinsons/biswas2024/README.md)) | the current rises while beta is above 0.104 µV and otherwise holds. It has no step down |
| **Dual LIF** (the same paper) | rises above 0.104 µV, falls below 0.052 µV, holds in between |
| **Self-tuning** ([Fleming, Orłowski, Lowery & Chaillet 2020](../../../../controllers/parkinsons/fleming2020selftuning/README.md)) | amplitude in proportion to beta, with a gain that adapts. We gave it the same 0.104 µV target |

**These runs use our first reading of the LIF controllers, and it differs from the paper's figures.** Ours climb at a steady 1 mA/s, and the dual LIF's current **ramps down** just as fast. Later, a maintainer traced the paper's Figs. 6
and 7: there the dual controller's current drops straight to about zero, and the climbs get faster with time ([more](../../../../controllers/parkinsons/biswas2024/README.md#settings)). We haven't run this test with the
drop. So what follows about how the dual LIF comes down is about the version that ramps. We also ran that one at 0.5 mA/s.

## The test

60 s on 12 seeds (210–221): the circuit's drive is low for 10 s, high for 20 s, then low for 30 s. Without DBS that puts beta at about 0.07, 0.24 and 0.07 µV. **The low level lies between the dual LIF's two targets.** That's our
choice, and it matters for what follows.

We wrote two yes-or-no questions down first. They're about what the change did, not about how good a controller is:

- **Is it as good as before?** Time above the target in the last 10 s of high beta is at most 10 points more than in a run where beta was high all along. Those runs exist for 6 of the 12 seeds, so this answer uses 6.
- **Does it turn down?** Its power in the last 10 s is at most half of what it was at high beta.

| Mean ± sd over seeds | Time above target: first 10 s of high beta | Last 10 s of high beta | Power there, % of 2.5 mA | Power, last 10 s of the run | As good as before? | Turns down? |
| --- | --- | --- | --- | --- | --- | --- |
| no DBS | 97% | 98% | 0 | 0 | | |
| constant 2.5 mA | 7% | 6% | 100 | 100 | | |
| on-off LIF | 8% | 0.4% | 112 | 113 ± 5 | yes | no |
| dual LIF with the ramp, 1 mA/s | 39% | 28% | 52 | 15 ± 13 | yes | yes, on average |
| dual LIF with the ramp, 0.5 mA/s | 51% | 28% | 50 | 26 ± 11 | yes | undecided |
| self-tuning | 46% | 36% | 72 | 21 ± 7 | yes | yes |

- **The on-off LIF never turns down.** That follows from its rule, which holds the current when beta is low, so it isn't a finding.
- **The dual LIF's average hides a wide spread:** after 60 s, five of its 12 runs were near 0 and seven weren't down yet. So we ran it on.

**How fast they catch the rise:** the time until the 1 s average of beta is back in the range it has at steady high beta. Dual LIF 2.8 s, at the slower ramp 4.3 s, self-tuning 2.8 s. On-off about 0, because its current was already high
before beta rose.

**Against self-tuning,** on the same seeds, in this test only, from the rise to the end of the run (10–60 s), with 90% intervals. The plan called a gap clear if it's over 5 points and its interval leaves out 0:

| Minus self-tuning, points | Time above target | Power |
| --- | --- | --- |
| on-off LIF | −31.1 [−31.7, −30.4] | +64.7 [62.6, 66.8] |
| dual LIF, 1 mA/s | −4.9 [−6.0, −3.7], under 5 | −12.2 [−16.1, −8.2] |
| dual LIF, 0.5 mA/s | −2.2 [−3.1, −1.3], under 5 | −9.2 [−11.8, −6.6] |

The plan also had a measure of beta removed per unit of power. It isn't shown yet: we don't want to order controllers by efficiency from one test of an incomplete set.

## How long the dual LIF takes to come down, with the ramp

We ran the same 12 seeds on to 90 s. This was planned after the first result. "Down" means the first 1 s average of the current at 0.4 mA or less.

**When beta settled between its two targets, the current took from about 5 s to nearly a minute to come down first:** 10 to 56 s in the 12 runs of the GPU version, and 5 and 18 s in two runs of the original model. That's with our ramp
down at 1 mA/s, not with the drop in the paper's figure.

- **It comes down, but doesn't always stay down.** In 8 of the 12 runs a later 1 s average went over 0.4 mA again. Mostly that was brief, but in two of them the current averaged more than that over 10 s, and so it did in one of the
  two runs on the original model.
- At 0.5 mA/s, 2 of 12 runs were down 30 s after the fall, against 5 of 12 at 1 mA/s.
- It falls only while beta reads under the lower target. At our low level that isn't often, and sometimes beta reads above the upper one and the current rises again. At another low
  level the time could be quite different. We haven't run any.

## Other changes

6 seeds each, GPU version only, described without a yes or no.

- **A slow rise and fall** (25 s up, 25 s down). Power near the peak, and 10 s after it was over: on-off 112 and 113%, dual LIF 50 and 18 ± 13%, self-tuning 70 and 27%.
- **Three fixed levels,** low, middle and high (0.225, 0.230 and 0.245 nA). Power: on-off 99, 107 and 113%, dual LIF 4, 36 and 51%, self-tuning 5, 49 and 70%. The LIF controllers' numbers come from 16 older runs.
- So the dual LIF uses 4% when it *starts* at low beta, and 15% on average when it *comes down* to it within 30 s. Where it comes from matters too.

## On the original model

Two seeds of the main test, with the rule written first. All 13 numbers we compared for these controllers lie within their limits, and so do the three for the one that isn't shown. **The limits are wide:** 26 and 39 points of power for the dual LIF after the
fall, and 16 for self-tuning. So this doesn't confirm how the dual LIF's runs spread. The slower ramp, the slow rise and fall, the fixed levels under control and the 90 s runs weren't checked there.

## Limits

- Time is squeezed. Real changes in beta take minutes to hours; ours take up to 25 s. That helps the on-off LIF, because its current only climbs.
- Every controller aims at a fixed level in µV. A weaker electrode signal would shift all of them, and we didn't test that.
- The dual LIF ran only with the ramp, and both LIF controllers only with a steady climb.
- One network, 12 seeds. Two levels decide most of this page.
- We didn't run self-tuning with its gain held fixed, so this doesn't show whether adapting the gain is what makes it turn down.

## Running it

```bash
bash twin/parity/varying_beta_gpu.sh step ...    # from extras/fleming2020: the main test; the script's header lists its arguments
bash varying_beta_neuron.sh                      # the original model, 2 seeds
bash twin/parity/varying_beta_gpu.sh rest ...    # the slow change and the fixed levels, once the check agrees
bash twin/parity/varying_beta_90s_gpu.sh ...     # the dual LIF to 90 s
```

`varying_beta.py score` and `falls` give the numbers. The protocol and the scores are in [`adapters/scenarios/varying_beta.py`](../../../../adapters/scenarios/varying_beta.py). This is the code of our runs with one
controller and the efficiency measure taken out. We scored the saved runs again with it, and every number that's left came out the same.

Patents that describe a method like self-tuning are on [its controller's page](../../../../controllers/parkinsons/fleming2020selftuning/README.md#patents).
