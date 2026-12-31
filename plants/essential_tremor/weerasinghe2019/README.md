# plants/essential_tremor/weerasinghe2019

> **in progress. a difference here may well be ours, not the paper's.**

The coupled-oscillator model of tremor in Weerasinghe, Duchet, Cagnan, Brown, Bick & Bogacz, "Predicting the effects of deep brain
stimulation using a reduced coupled oscillator model" (2019, PLOS Comput Biol 15:e1006575, CC BY 4.0,
[doi](https://doi.org/10.1371/journal.pcbi.1006575)).

Tremor comes from a population of oscillators that pull each other into step (a Kuramoto model). A pulse shifts each oscillator by an
amount that depends on where it is in its cycle, Z(θ). Summed over the population, that changes the tremor's amplitude ρ and phase ψ. The
paper gives both changes as formulas of ρ and ψ: the amplitude response curve and the phase response curve.

**State: being checked.** Two of the paper's figures have scores so far. Everything here comes from the paper and its S1 Appendix. We haven't
opened the authors' code, and we didn't fetch the patient recordings.

## Scores so far

The question is whether the full simulated population does what the formulas and the text say. We wrote down what would count as a match
before these runs. The limits (25%, 0.7 and 0.05) are ours: we didn't find an error size in the paper.

**6 of 8 checks pass**, on the mean over five seeds.

| Figure | What we looked for | Ours | Pass |
| --- | --- | --- | --- |
| 4, Z = -sin(3θ) | amplitude curve grows from ρ 0.35 to 0.70: size ratio at most 1 | 0.47 | yes |
| | amplitude curve shrinks from ρ 0.70 to 0.90: 0.70 over 0.90 at least 1 | 1.68 | yes |
| | phase curve grows from ρ 0.35 to 0.70: size ratio at most 1 | 0.40 | yes |
| | phase curve grows from ρ 0.70 to 0.90: size ratio at most 1 | 0.65 | yes |
| | amplitude curve within 25% of Eq. 26 at every ρ | 26.2% | **no** |
| | phase curve within 25% of Eq. 27 at every ρ | 29.3% | **no** |
| 7, random Z | amplitude curve goes with the phase curve's negative slope: median correlation at least 0.7 for one to four harmonics | lowest 0.898 | yes |
| | those medians within 0.05 of the ones from the formulas | 0.007 off (0.015 on the worst seed) | yes |

Two of the five seeds pass all six checks of Fig. 4, and all five pass both checks of Fig. 7. The Fig. 7 medians are 0.999, 0.962, 0.920 and
0.898 for one to four harmonics.

**The two misses** come from the lowest amplitude, ρ = 0.35. At 0.70 and 0.90 both curves are within 10% on average. At 0.35, seed by seed:

| Seed | 10 | 11 | 12 | 13 | 14 | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| ρ the population reached | 0.383 | 0.301 | 0.444 | 0.376 | 0.348 | 0.371 |
| amplitude curve, off by | 24.9% | 20.3% | 46.8% | 20.0% | 18.9% | 26.2% |
| phase curve, off by | 39.3% | 41.0% | 28.0% | 20.5% | 17.6% | 29.3% |

We think most of this is chance, from drawing 3000 frequencies at random. In a second version we wrote separately from the paper (not in this
repo), the amplitude curve's average miss at 0.35 falls from 25% with 3000 oscillators to 11% with 12,000 and 6% with 48,000. We looked at
that after the runs, so it doesn't change the score. With evenly spaced frequencies, an option we planned beforehand, the two misses are
8.1% and 7.4%, and all six checks pass. That one gives the same numbers on every seed, so it counts as one run.

**Not scored yet:**

- **Figs. 2 and 14.** Their amplitudes are only in the figures' legends, which a person still has to read. We haven't run them.
- **The S1 Appendix's check of power at negative frequencies.** We found the length of a trial only on a figure's axis. We'll show our run
  once a person has checked that reading.

**The runs:** December 25, 2026, in double precision, on seeds 10 to 14 (20 to 24 for evenly spaced frequencies). Since then only comments and file
locations have changed in the model. One seed takes well under a minute:

```python
from adapters.weerasinghe2019_panels import correlation, curves

shared = {"n": 3000, "dt": 0.001, "settle_s": 30, "frequencies": "random", "start": "synchronized",   # or "quantile": evenly spaced
          "n_phases": 36, "intensity": 0.04}
fig4 = curves({**shared, "rho": [0.35, 0.7, 0.9], "z": {"b": [0, 0, -1]}}, seed=10)["features"]
fig7 = correlation({**shared, "rho": [0.4, 0.6, 0.8], "curves": 30}, seed=10)["features"]
print(dict(zip(fig4["x"], fig4["y"])))
print(dict(zip(fig7["x"], fig7["y"])))
```

## Try it

```python
from plants.essential_tremor.weerasinghe2019 import Fourier, WeerasinghePlant

plant = WeerasinghePlant({"rho": 0.7, "z": Fourier(b=(-1.0,))}, seed=0)
```

[`controllers/essential_tremor/weerasinghe2019/`](../../../controllers/essential_tremor/weerasinghe2019/README.md) has the paper's
phase-locked and hybrid stimulation. The plant starts at the paper's intensity, 0.04, which is far too weak for a single pulse to show, so
controllers need to set a stronger one.

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| time unit | seconds, so ω₀ = 30 is 4.8 Hz |
| how frequencies are drawn | independent Cauchy draws; evenly spaced quantiles as an option |
| starting phases, settling time | all equal, 30 s |
| how a pulse's effect is separated from the ongoing motion | against the same state without the pulse |
| how many phases are stimulated | 36. The Fig. 7 medians depend on it: for four harmonics the formulas give 0.96 with 12 phases and 0.90 with 36 |
| how many populations | five, one per seed |
| the neuron behind Fig. 5, which comes from another paper, and its Z | not built |
| settings for the hybrid strategy | required arguments, no defaults |

## Limits

- No patient is modelled: we found no fitted values in the paper. Table 1 and Figs. 9–12 use patient recordings, so they aren't rebuilt.
- The main model has no noise, so its amplitude stays put instead of waxing and waning like tremor.
- We found no simulation of high-frequency trains or of the hybrid strategy in the paper, so we can't compare what they do here.
- A pulse is one 1 ms time step, not a real pulse width.

## Files

| File | Holds |
| --- | --- |
| `params.py` | the values printed in the paper, with where each one is |
| `response.py` | the formulas: Z as a Fourier series, the two response curves (Eq. 22–28), their correlation |
| `model.py` | the full population, and what one pulse does to it |
| `controlled.py` | `WeerasinghePlant`, the shared `Plant` interface: signals `activity`, `rho` and `psi_rad` |

[`adapters/weerasinghe2019_panels.py`](../../../adapters/weerasinghe2019_panels.py) runs the comparisons. Tests: `test_weerasinghe2019.py` here,
and `test_weerasinghe2019_hybrid.py` and `test_weerasinghe2019_panels.py` in `tests/`. They check the code on cases with a known answer
and on short runs, not the paper's results.
