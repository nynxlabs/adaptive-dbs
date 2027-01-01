# plants/parkinsons/west2022

> **in progress. a difference here may well be ours, not the paper's.**

The average activity of nine groups of cells in six areas: motor cortex (M2), striatum, GPe, STN, GPi and thalamus. The model was fitted
to recordings from rats with a model of Parkinson's disease, and the paper times stimulation of the cortex to the rhythm it reads in the
STN. From West, Magill, Sharott, Litvak, Farmer & Cagnan (2022), "Stimulating at the right time to recover network states in a model of
the cortico-basal ganglia-thalamic circuit" (PLOS Comput Biol 18:e1009887, [doi](https://doi.org/10.1371/journal.pcbi.1009887), CC BY 4.0).

**State: being checked.** 2 of our 24 checks pass so far. Three more were missed, and the other 19 haven't been run, because they need two
values [we haven't found yet](#what-we-didnt-find-and-chose-ourselves). Everything here is written from the paper and its supplement, and
this is how far we got. We haven't opened the authors' code.

## What it is

Four of the nine groups are layers of the cortex: middle, superficial, deep, and interneurons. Each group's average voltage follows a
second-order equation, driven by the other groups through sigmoids, by other areas with delays of 1 to 15.5 ms, and by white noise. The
constants are the paper's fit (S1 Appendix, "Posterior" column).

Four more network states scale one pathway into the STN. PS is the pathway from the GPe, HD the direct one from the cortex:

| State | What changes |
| --- | --- |
| `fitted` | nothing |
| `ps_up`, `ps_down` | GPe to STN at 145%, 30% |
| `hd_up`, `hd_down` | cortex to STN at 350%, 30% |

## Try it

`R` and `sigma` below are made up, so the code has something to run on. They aren't the paper's, and nothing they give says anything about it.

```python
from adapters.interface import StimCommand
from adapters.pairing import Adapter
from controllers.parkinsons.west2022 import PhaseLocked, envelope_threshold
from plants.parkinsons.west2022 import WestPlant

plant = WestPlant({"R": 0.6, "sigma": 1.0, "h_ms": 0.05}, seed=0)
plant.reset()
rest = plant.step(30.0, StimCommand()).observation.values["stn_v"]      # 30 s without stimulation
controller = PhaseLocked(shift_rad=2.6, amplitude=0.25, threshold=envelope_threshold(rest, 1000.0))
trace = Adapter(controller, plant).run(30.0, seed=0)
```

Stimulation is a sine wave added to the superficial layer of the cortex (`stim_site="stn"` moves it). Its amplitude is a fraction
of `sigma` times that group's noise gain. By default the superficial layer gets no noise of its own, so there it's a fraction of the noise the
other layers get. There are no pulses, so pulse rate and energy read zero.

## Scores so far

We wrote the checks down before any scored run, from numbers printed in the text, tables and captions. None comes from reading a plot. How
close is close enough was our choice.

| Runs | Checks passed |
| --- | --- |
| search for the two values we didn't find | 1 of 2 |
| the controller's phase estimate on a noisy sine wave | 1 of 3 |
| the five network states | not run (6 checks) |
| stimulation at 12 phases, and two control conditions | not run (7 checks) |
| how close stimulation brings the network to another state | not run (6 checks) |
| **All** | **2 of 24** |

**The search.** The equations need the slopes of the sigmoids, `R`, and the strength of the noise, `sigma`. We tried 7 slopes from 0.9 to 1.5, the
same one for all nine groups, with 5 noise strengths: 35 pairs, each with one 128 s run per state (seed 0). We asked for the three things in the last
row. "About 2" is how we read the paper's definition of these two states:

| Noise `sigma` | Strongest STN rhythm, fitted state | STN beta in `ps_up`, times the fitted state's | STN beta in `hd_up`, times the fitted state's |
| --- | --- | --- | --- |
| 0.3 | 15 to 21 Hz | 1.5 to 1.7 | 8 to 2,400 |
| 3 | 15 to 20 Hz | 1.4 to 1.5 | 7 to 28 |
| 10 | 15 to 17 Hz | 1.5 | 4.8 to 5.4 |
| 30 | 12 to 13 Hz | 1.7 to 1.9 | 1.8 to 2.2 |
| 100 | 6 Hz | 1.7 to 1.8 | 1.6 |
| **what we looked for** | **14 to 21 Hz** | **about 2** | **about 2** |

- **Passed:** some pairs put the STN rhythm between 14 and 21 Hz.
- **Missed:** none of those also brings both states close to double. The best is `R` = 1.5 with `sigma` = 10: 17 Hz, 1.53 and 4.90 times.
  Our score for it, |log2(ratio / 2)| added up over the two states, is 1.68, and we allow 0.8.
- **This doesn't settle it.** One slope for all nine groups is our simplification: in the paper each group has its own. We tried nothing between
  10 and 30, where `hd_up` comes down to double while the rhythm slows out of the band. The best pair is at the edge of the slopes we tried.
  And it's one seed.
- **We'd had a look first.** We picked which slopes to try with the small-noise theory in `linear.py`, using the same two targets.

We had decided on one search and no second one, so it stops there for now.

**The phase estimate.** Every 5 or 25 ms, the controller estimates where the rhythm is in its cycle. The paper tests this on a noisy 18 Hz sine wave (S4
Appendix). The score is 1 if the estimate stays perfectly locked to the phase of the full recording. Ours is the mean of five seeds (10 to 14),
80 s each. We allow 0.02 either way, and each check comes out the same on every seed:

| Updated every | Part of the signal | Paper | Ours (range) | Check |
| --- | --- | --- | --- | --- |
| 25 ms | all of it | 0.952 | 0.952 | not scored: we set our noise with it |
| 5 ms | all of it | 0.957 | 0.959 (0.958 to 0.960) | passed |
| 5 ms | amplitude above its median | 0.9542 | 0.975 (0.975 to 0.976) | missed |
| 25 ms | amplitude above its median | 0.9355 | 0.969 (0.968 to 0.970) | missed |

Both misses are on the strong parts of the signal, where our estimate locks more closely than the paper's numbers. We didn't find how strong the
noise was or how it was made. Ours is white noise at 1,000 samples a second, about 10.5 to 11 dB stronger than the sine. That may be why. We
haven't tested it.

**The runs:** December 25, 2026, in double precision. Since then only comments, names and file locations have changed in the code they use. On one
processor thread the search took 26 minutes, and the phase check about a minute per seed:

```python
from adapters.west2022_panels import calibrate, phase

estimate = phase({"seconds": 80, "bisections": 12, "match_plv": 0.952}, seed=10)["features"]
search = calibrate({"h_ms": 0.005, "column": "posterior", "sigmoid": "printed", "noise": "table", "seconds": 128,
                    "R_grid": [0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5], "sigma_grid": [0.3, 3, 10, 30, 100]}, seed=0)["features"]
for table in (estimate, search):
    print(dict(zip(table["x"], table["y"])))
```

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| the sigmoid slopes, `R` | required, with no default |
| the strength of the noise, `sigma` | required, with no default |
| the noise gain of the cortex's superficial layer | 0.9364, which the middle and deep layers share |
| how often signals are saved | 1,000 times a second |
| which way the phase between cortex and STN is counted | cortex minus STN |
| the random seeds | 0 for the search, 10 to 14 for the rest |
| how to take a spectrum of a stretch shorter than 1 s | fill it up to 1 s with zeros |
| which stretches without stimulation to compare with | the ones where the same trigger would have started it |

For a few more settings we picked one option and kept the others as switches:

| Setting | We use | Also available |
| --- | --- | --- |
| `noise`: the cortical layers that get noise | middle and deep | `"equations"` (superficial and deep), `"middle"` |
| `stim_scaling`: how the sine wave enters a time step | like the noise, times √h, so its effect depends on the step | `"drift"`, times h |
| `h_ms`: the time step | 0.005 ms | any; at 0.5 ms, beta read 7 to 17% higher than at 0.05 ms, on made-up settings |
| `column`: the fitted values | the posterior column | `"log_scaled"`: most of them worked out from the log scaling column |
| `sigmoid` | as in Eq. 2 | `"centred"`, zero at rest |
| the controller's `amplitude` | 1/4 of the noise | any; 1/3 is the other one we plan to run |

**From similar work.** An earlier paper from the same group (West et al. 2021, [doi](https://doi.org/10.1016/j.neuroimage.2021.118020)) starts its fit of
this kind of model from a slope of 2/3 for every group, and a related model (van Wijk et al. 2018,
[doi](https://doi.org/10.1016/j.neuroimage.2018.08.039)) centres its sigmoid. Both are starting points to try, not this paper's values. We haven't
scored anything with them yet.

## You could help by

- looking for the fitted slopes and the noise strength in places we haven't read, such as the paper's 2020 preprint on bioRxiv;
- telling us how the noise in the phase test was made, if you know a source.

## Files

| File | Holds |
| --- | --- |
| `params.py` | the constants, and where each one is in the paper |
| `model.py` | `CBGT`, the simulation (numba) |
| `linear.py` | the model for small noise, in closed form: resting point, stability and spectrum. The tests hold the simulation to it |
| `controlled.py` | `WestPlant`, the shared `Plant` interface: the voltage of each of the six areas |
| `analysis.py` | the paper's measures: spectra, bursts, phase locking, and how alike two states are |

[`adapters/west2022_panels.py`](../../../adapters/west2022_panels.py) runs the comparisons, and the controller is in
[`controllers/parkinsons/west2022/`](../../../controllers/parkinsons/west2022/README.md). Tests: `test_west2022.py` here and
`tests/test_west2022_controller.py`. They check the code, not the paper's results.
