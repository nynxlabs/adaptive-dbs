# controllers/parkinsons/dastin2025

> **in progress. a difference here may well be ours, not the paper's.**

Bayesian optimization of stimulation settings, and made-up patients to test it on. From Dastin-van Rijn & Widge, "Failure modes and
mitigations for Bayesian optimization of neuromodulation parameters" (2025, J Neural Eng 22:036038, CC BY 4.0,
[doi](https://doi.org/10.1088/1741-2552/ade189)).

**State: being checked.** Everything here comes from the paper alone, and this is how far we got. We haven't opened the authors' code.
**Some of the misses below come from our own misreadings of the paper**, and [we say which](#what-we-got-wrong). We haven't fixed them or
run anything again yet.

## What it is

Bayesian optimization tries a setting, measures how well it did, and uses a model of everything it has seen to pick the next one. The paper
asks when that breaks down because the effect of stimulation is small next to the noise of each measurement. It isn't about Parkinson's in
particular, and there's no brain circuit in it. It's here because other controllers, like [Grado et al.'s](../grado2018/README.md), tune
themselves the same way.

- **The search** (`block_bo.py`): `BlockBO` runs 8 sessions of 150 trials, and refits its model's scales between sessions. Five rules can
  pick the next setting: `max_variance`, `ucb`, `gibbon`, `eps_greedy` and `pf_gibbon`. `random` picks are there for comparison.
- **The test surfaces** ([`adapters/dastin2025.py`](../../../adapters/dastin2025.py)): each one stands for a patient. It takes an amplitude
  (0 to 500 µA) and a pulse width (0 to 200 µs) and gives one noisy score. A safety limit cuts off one corner, and the effect size, from
  0.1 to 0.6, says how large the best effect is next to the noise. It's a cheap place to try an optimizer before a circuit. It isn't a
  `Plant`: it has no time and no brain signal.

The paper also has a fix, a search that stays away from the edges. We haven't built it: we didn't find its kernel's formula or scale in the
paper.

## Scores so far

We settled the checks, settings and seed before the runs. They use only numbers and sentences printed in the paper, never a value read off a
plot. How close counts as a match is our choice.

### The search: 8 of 16

240 surfaces, 40 at each effect size, with all six ways of picking on each. A score of 1 means the search found the best setting, and 0 means
its pick does nothing. They're medians over the surfaces.

| Check | Paper | Ours | |
| --- | --- | --- | --- |
| GIBBON after 8 sessions (within 0.10) | 0.886 | 0.744 | no |
| best rule after the first session (within 0.10) | 0.073 | 0.169 | yes, just |
| best rule at effect size 0.1 (within 0.20) | 0.223 | 0.090 | yes |
| GIBBON at effect size 0.2 (within 0.20) | 0.7 | 0.254 | no |
| every rule at effect sizes above 0.3 | over 0.8 | lowest 0.555 | no |
| every rule beats random picks | yes | only ε-greedy | no |
| maximum variance does worst of the five | yes | yes | yes |
| GIBBON and ε-greedy beat random picks at effect size 0.1 | yes | 0.00 and 0.09, random 0.16 | no |
| UCB and maximum variance don't, at 0.1 | yes | yes | yes |
| fewer picks on the edges by the last session, for every rule | yes | not for maximum variance (56% to 71%) | no |
| UCB and maximum variance pick the edges most | yes | 54% and 71%, the others 36 to 43% | yes |
| more picks on the edges go with worse scores (sign only) | slope -0.105 | slope -0.040 | yes |
| that link is significant | p < 7.08e-50 | p = 6e-70 | yes |
| GIBBON is the best rule | yes | ε-greedy is, 0.827 | no |
| GIBBON is the best rule at effect size 0.2 | yes | ε-greedy is, 0.663 | no |
| small effects draw more picks to the edges, except for maximum variance | yes | yes | yes |

Our medians after 8 sessions:

| Rule | All | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| maximum variance | 0.52 | 0.00 | 0.28 | 0.46 | 0.62 | 0.55 | 0.89 |
| UCB | 0.72 | 0.02 | 0.30 | 0.72 | 0.73 | 0.92 | 0.92 |
| GIBBON | 0.74 | 0.00 | 0.25 | 0.82 | 0.89 | 0.79 | 0.93 |
| ε-greedy | 0.83 | 0.09 | 0.66 | 0.80 | 0.88 | 0.87 | 0.93 |
| PF-GIBBON | 0.80 | 0.00 | 0.30 | 0.77 | 0.89 | 0.90 | 0.95 |
| random picks | 0.81 | 0.16 | 0.68 | 0.74 | 0.89 | 0.90 | 0.90 |

In ours too, the searches do badly at small effects, and picks pile up on the edges. Which rule does best is where we differ.

Say these with the 8 of 16:

- **It's one seed.** GIBBON's 95% interval, over the surfaces, is 0.67 to 0.83. Each effect size rests on 40 surfaces.
- **Two of the passes are weak.** The first session's limit is 0.173, and a search that learned nothing would pass that check too. The limits
  at effect size 0.1 are wide.

### Variance at the edges: 7 of 10

The model is least sure at the edges of the space, which is what draws picks there. This test fills a 1D, 2D or 3D box evenly with 2 to
1024 samples, and compares the model's variance on the boundary with the variance inside. We ran it with two noise levels. The first is
the noise of the search above, and the one we'd chosen to count. We didn't find the paper's.

| Check | Noise variance 1 | Noise variance 0.0001 |
| --- | --- | --- |
| the ratio is larger at 1024 samples than at 2, for three kernels | yes | yes |
| it rises steadily, Matérn kernel | yes | no |
| it rises steadily, RBF kernel | yes | no |
| it rises steadily, rational quadratic kernel | yes | no |
| 3D has the largest ratio at every sample count | no, at 0 of 10 | no, at 1 of 10 |
| 3D is above 2D, and 2D above 1D, at every count | no, at 0 of 10 | no, at 0 of 10 |
| the ratio grows with the length scale, in all 12 cases | no, 1D misses | no |
| more samples take more extra boundary samples to even out | yes | yes |
| longer length scales take more | yes | yes |
| more dimensions take more | yes | yes |
| **Total** | **7 of 10** | **4 of 10** |

The paper says the variance at the edges is orders of magnitude greater. We didn't find the settings for that, so it isn't a check. Our
largest ratio is 3.4, or 22.5 with the low noise, and those compare averages, which is [a misreading of ours](#what-we-got-wrong).

## What we got wrong

After scoring, we went back to the paper with fresh eyes, and found two misreadings of ours, and a third that we think is one. **The
scores above still have them in.**

1. **The variance ratio is a sum, and we compared averages.** That's behind both misses on 1D, 2D and 3D. Turned into sums over the whole
   box, the same results at noise variance 1 put 3D above 2D above 1D at all 10 sample counts. The checks on extra boundary samples keep
   the average.
2. **The length scale check was stricter than the paper.** The paper says the ratio grows up to a maximum. We asked for growth all the way.
   At noise variance 1, our 1D ratio rises to a maximum, at a length of 0.35 to 0.44, and then falls.
3. **We probably gave random picks too much help.** Ours train the same model as every rule, and the model then chooses the final setting.
   The paper says every rule is ahead of random after one session, which fits a random setting being the answer itself much better. On our
   surfaces such a setting scores about 0.17, and our lowest rule ends at 0.52. So "every rule beats random picks" is probably our miss.

They don't explain everything. We're still looking for why GIBBON ends lower, why it isn't the best rule, why some rules stay under 0.8 above
effect size 0.3, and why maximum variance keeps going to the edges. In a small separate test, changing one of our own choices took GIBBON at
effect size 0.2 from 0.20 to 0.72 (24 surfaces). The same change took its first session to 0.54 (60 surfaces), further from the paper, so we
haven't adopted it.

Any new score will go next to these ones, marked as made after we'd seen the results.

## Run it

Both runs are from December 26, 2026, in double precision, on seed 101. The search took 31 minutes on 8 processes, and each variance run about
5 minutes. Nothing in the variance test is random. Since then only comments, names and file locations have changed in the code they use.

```python
from adapters.dastin2025_panels import boundary_variance, standard_bo

search = {"edge_reading": "sigmoid", "surfaces_per_effect": 40, "n_grid": 41, "n_curve": 60, "logit_clip": 0.01, "workers": 8,
          "start_points": [[0, 0], [150, 0], [300, 0], [300, 50], [150, 50], [0, 50]]}
edges = {"counts": [2**k for k in range(1, 11)], "mid_length": 0.5, "mid_count": 256, "noise_var": 1.0, "n_side": 21,
         "length_counts": [16, 64, 256, 1024], "balance_counts": [16, 64, 256, 1024], "balance_limit": 2000}
if __name__ == "__main__":
    for table in (standard_bo(search, seed=101)["features"], boundary_variance(edges, seed=101)["features"]):
        print(dict(zip(table["x"], table["y"])))
```

To search one surface yourself, in a few seconds:

```python
import numpy as np

from adapters.dastin2025 import SPAN, candidates, draw_surface
from controllers.parkinsons.dastin2025 import BlockBO

rng = np.random.default_rng(0)
patient = draw_surface(0.5, rng)                       # effect size 0.5
settings = candidates(patient.bound, n_grid=21, n_curve=20).u
start = np.array([[0, 0], [150, 0], [300, 0], [300, 50], [150, 50], [0, 50]]) / SPAN
search = BlockBO(settings, start, patient.sample(start, rng), "eps_greedy", rng)
for session in range(3):
    for trial in range(150):
        pick = search.ask()
        search.tell(patient.sample(settings[pick], rng)[0])
    search.end_block()
    print(settings[search.best()] * SPAN, patient.performance(settings[search.best()]))      # µA and µs, and the score
```

## What we chose ourselves

| Choice | Ours |
| --- | --- |
| number of surfaces | 40 at each of the six effect sizes, 240 in all |
| how the effect fades to 0 within 0.2 of an edge | an S-shaped curve. `edge_reading="power"` is a plainer one, not scored |
| distance to an edge | the shortest straight line, with both axes scaled to 0 to 1 |
| the six starting settings | the ones in the code above, in µA and µs |
| surfaces whose highest point is further from 0 than their lowest | drawn again |
| where the search looks | a 41 by 41 grid of safe settings and 60 points along the safety limit, instead of a continuous space |
| fitting the model | one length scale for both axes (0.01 to 10), output variance 0.0001 to 100, both starting at ln 2, no priors |
| GIBBON | the usual one-point formula, with 10 draws of the best value per trial |
| trade-off points for ε-greedy and PF-GIBBON | the exact set over the grid, one picked evenly at random |
| random picks | never on an edge; the same model and final pick as the rules |
| when a session is scored | after the model is refitted |
| picks on an edge | exactly on it, as a share of that session's 150 trials |
| scores at or below 0 in the regression | clipped to 0.01 to 0.99 |
| the variance test | 21 points per side in every dimension, output variance 1, length 0.5 where it isn't varied |

## Files

| File | Holds |
| --- | --- |
| `block_bo.py` | the model, the five rules and `BlockBO` |
| [`adapters/dastin2025.py`](../../../adapters/dastin2025.py) | the test surfaces and their safety limit |
| [`adapters/dastin2025_panels.py`](../../../adapters/dastin2025_panels.py) | both tests, and the numbers our checks read |

It needs scipy (the `bo` extra). Tests: `tests/test_dastin2025.py`. They check the code, not the paper's results.
