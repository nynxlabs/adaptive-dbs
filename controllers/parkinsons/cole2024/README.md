# controllers/parkinsons/cole2024

> **in progress. a difference here may well be ours, not the paper's.**

SAFE-OPT, a search for a good stimulation amplitude that tries to stay below the amplitudes that do harm. From Cole, Connolly, Ghetiya,
Sendi, Kashlan, Eggers & Gross, "SAFE-OPT: a Bayesian optimization algorithm for learning optimal deep brain stimulation parameters with
safety constraints" (2024, J Neural Eng 21:046054, CC BY 4.0, [doi](https://doi.org/10.1088/1741-2552/ad6cf3)).

**State: built, parts only.** The search is here and its tests pass, but we have none of the paper's simulated subjects to run it on. So
nothing has been compared with the paper yet, and there are no scores. We worked from the paper and its supplement alone, and this is how far
we got. We haven't opened the authors' code or data.

The paper isn't about Parkinson's in particular, and there's no brain circuit in it. It tests the search in healthy rats, with stimulation of
the hippocampus and a memory score as the side effect. It's here because other controllers, like [Grado et al.'s](../grado2018/README.md),
learn their settings by trying them too.

## What's here

| Part | From | What you can use it for |
| --- | --- | --- |
| `SafeOpt`, the search | Algorithm 2, Eqs. 1 to 9 | finding an amplitude on any score you can measure, where a score of 0 or less is unsafe |
| the same search without the safety rule (`beta=None`) | Algorithm 1 | comparing the two |
| `HyperPrior`, what earlier subjects teach the next search | section 2.3.3 | starting from what earlier subjects showed, not from nothing |
| [`adapters/cole2024.py`](../../../adapters/cole2024.py): `FittedSubject`, a made-up subject fitted to scores you give it | sections 2.2.1 and 2.4 | trying a search many times without an animal |
| the same file: final error, overshoot, samples to converge, and the memory score itself | sections 2.1.4, 2.5 and 3.4.2 | scoring a search |

After each sample the search fits two models: one of the score, which says what's safe, and one of the score times the amplitude, which is what
it tries to make as large as it can. The safety rule trusts its model, so it lowers the risk of an unsafe amplitude but doesn't rule one out.
The final pick, `best_v()`, is made over every amplitude (Algorithm 2, line 9), not only the ones the safety rule allows.
Report a trial stopped for a bad reaction as a score of -1, as the paper does, so the search learns from it.

It isn't connected to our shared interface: it takes one amplitude and one score per trial, not a brain signal over time.

## What's missing

| We didn't find | What it's needed for |
| --- | --- |
| the six rats' scores (175 trials), or the models fitted to them. The paper says the data are in its authors' repository | the simulated subjects, and so every simulation in the paper |
| the weights chosen for SAFE-OPT (`eta`, `beta`, `alpha`) | running the search as the paper did |
| the 30 combinations of weights it compared (we have their ranges) | its main simulation |
| how the models were fitted: starting points and limits | every search; with three samples these can decide the fit |
| how wide the added curve is in the 2D and 3D versions | those versions, which we haven't built |

**Next:** once we have the scores, we'd fit the six subjects, check them against the ranges the paper gives, and only then run the search on them.

## What you have to choose

These are required arguments, with no defaults:

- `eta`, `beta`, and `alpha` if you use a `HyperPrior`. For the search without the safety rule, the paper's `eta` is 0.4 (`ETA_PLAIN_BO`);
- `FitSetup`: starting points and limits for each fit;
- `Choices.sd_with_noise`: whether the uncertainty in Eqs. 7 and 9 includes the noise of a measurement;
- `Choices.share_hyper`: whether the second model reuses the first one's fitted values;
- `HyperPrior.from_subjects`: whether to average logs, and which variance;
- `FittedSubject`: whether a simulated score includes the noise of a measurement.

## Our choices

- **Nothing safe left:** the search stops with `NoSafeAmplitude`.
- **Ties** go to the lowest amplitude.
- **Random first amplitudes** come from the grid of 0.05 V steps, and may repeat.
- **Uncertainty** in Eqs. 7 and 9 is a standard deviation.
- **Simulated scores** outside -1 to 1 are cut off there, not drawn again.
- **A subject's true curve** is its mean score times the amplitude, not a second fitted model.

## Try it

On an invented curve, so its numbers say nothing about the paper. It's safe below 2.4 V, and best at 1.2 V:

```python
from controllers.parkinsons.cole2024 import Choices, FitSetup, Hyper, SafeOpt
from controllers.parkinsons.cole2024.safe_opt import SAFE_BURN_IN_V, amplitude_grid, run_search

score = FitSetup(starts=(Hyper(0, 2, 0.5, 0.2),), lower=Hyper(-1, 0.3, 0.05, 0.02), upper=Hyper(1, 10, 2, 1))
area = FitSetup(starts=(Hyper(0, 2, 1, 0.3),), lower=Hyper(-3, 0.3, 0.05, 0.02), upper=Hyper(3, 10, 5, 2))
search = SafeOpt(amplitude_grid(5.0), eta=0.4, beta=1.0, burn_in_v=SAFE_BURN_IN_V,
                 choices=Choices(sd_with_noise=False, share_hyper=False), fit_ds=score, fit_da=area)
run_search(search, lambda v: 0.6 - 0.25 * v, n_max=15, stop_when_converged=True)
print(search.v, search.best_v())      # the amplitudes it tried, and its pick, in volts
```

It needs scipy (the `bo` extra). Tests: `tests/test_cole2024.py`, on invented curves. They check the code, not the paper's results.
