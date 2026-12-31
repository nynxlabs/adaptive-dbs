# plants/essential_tremor/duchet2021

> **in progress. a difference here may well be ours, not the paper's.**

The Wilson-Cowan model of essential tremor in Duchet, Weerasinghe, Bick & Bogacz (2021, J Neural Eng 18:046023, CC BY 4.0,
[open copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC7610712/)): an excitatory population (the VIM, whose activity E stands for the
tremor) and an inhibitory one (the nRT), with noise. The paper uses three versions of it, each fitted to one patient, to ask whether
stimulation timed by *isostable* amplitude beats stimulation timed by Hilbert amplitude.

**State: being checked.** Three of the paper's comparisons have run, with the settings below. Its energy comparison and its doubled-noise
case haven't.

## Where the settings come from

Going off the paper alone, we got the equations, the algorithms, the field settings and the stimulation magnitudes. We didn't find the
fitted model parameters in it: it takes its fits from an earlier paper, Duchet, Weerasinghe, Cagnan et al. (2020, J Math Neurosci 10:4,
CC BY 4.0, [open copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC7105566/)), and points there for the tracker too. Reading that one was our
second step, similar work, and `similar_work.py` keeps what came from it apart. **Every score below needs both papers.** We haven't
opened the authors' code.

| Setting | Value | From |
| --- | --- | --- |
| equations, fields, both algorithms, the discount factor | `params.py` and the code | the 2021 paper |
| size of a pulse, one jump of E without delay | 0.001684, 0.00598, 0.001686 for patients 1, 5, 6, times the paper's ratios | the 2021 paper |
| time step | 1 ms, and one comparison repeated at 0.1 ms | 1 ms: the 2021 paper. 0.1 ms: **similar work** |
| all eight model parameters per patient | `PATIENT_FITS` | **similar work** (2020 paper, Table 2) |
| zero-crossings | E centred on its mean over 20 periods after a 40-period ramp-up; a crossing goes from 0.2 SD below to 0.2 SD above | **similar work** (2020 paper, appendix 7) |
| time without stimulation before a trial | 200 periods | **similar work** (2020 paper, appendix 7) |
| when a pulse lands | inside the Euler update | **similar work** (2020 paper, section 5.1) |
| the choices listed [further down](#what-we-didnt-find-and-chose-ourselves) | | ours |

The two papers print the same pulse sizes, to every digit. With the 2020 paper's parameters, our Jacobians and decay ratios come out as
it prints them (`test_duchet2021.py`). It also fits a delay and describes a pulse as six bursts; we use neither.

## Scores so far

Each case is one patient, one pulse size and one discounting value b: 36 in all, 30 trials of 5000 s each. *Power* is the power of E, and
lower is better. We wrote down what would count as a match before these runs; the limits of 27 and of 5% are ours.

| Comparison | What we looked for | Ours, 1 ms step | The paper |
| --- | --- | --- | --- |
| Quick field estimates | isostable beats mean-centered Hilbert in at least 27 of 36 cases | **36 of 36** | "clearer advantage" for isostable |
| | method factor p ≤ 0.05, on single trials | **p = 9e-52** | p < 1e-15 |
| Full field estimates | method factor p ≥ 0.05, on single trials | **p = 0.89** | p = 0.0605 |
| Phase-locked pulses against quick isostable at b = -5 | isostable wins in 8 cases, one per patient and pulse size; the ninth is the paper's exception | **8 of 8** | all but patient 1 at the smallest pulse, where they're similar |

In the ninth case, patient 1 at the smallest pulse, we get 86.8% of the unstimulated power with isostable and 88.4% with phase-locked pulses.

**Two p-values, two tests.** Both are F-tests of the method factor in the paper's model, `power ~ method*stim*b + (1 | patient)`, with
Satterthwaite's degrees of freedom. They differ in what one row of data is:

| Quick fields, 1 ms | Rows | F | p |
| --- | --- | --- | --- |
| on single trials, the test we chose beforehand | 3,240 | 122 | **9e-52** |
| on condition means, each the average of 30 trials | 108 | 1.8 | **0.18** |

We didn't find in the paper which one its rows are. Averaging leaves far fewer rows, so the gap between our two numbers may come only from
how we test. The 36 of 36 doesn't use either. With full fields the two are 0.89 and 1.00.

**How big the difference is**, isostable minus Hilbert, in points of unstimulated power (negative: isostable is better), averaged over
12 cases per patient, with the number of cases isostable wins:

| Patient | Quick, mean-centered | Quick, FP-centered | Full, mean-centered | Full, FP-centered |
| --- | --- | --- | --- | --- |
| 1 | -18.9 (12) | -21.3 (12) | +0.8 (4) | -0.6 (9) |
| 5 | -22.0 (12) | -12.1 (12) | -4.7 (12) | +0.2 (7) |
| 6 | -10.1 (12) | -4.5 (9) | -4.4 (12) | +0.2 (5) |
| all | -17.0 (36) | -12.6 (33) | -2.8 (28) | -0.0 (21) |

A high p with full fields means "no clear difference in this test", not "the same". All our trials share their noise between methods, which
this test doesn't use. Compared pair by pair, isostable is still 2.8 points better than mean-centered Hilbert (standard error 0.07).

**The time step.** We run at 1 ms, the step the 2021 paper prints. The 2020 paper finished its fits at 0.1 ms, so we repeated the quick
comparison there, as a check of our own:

| Quick fields | 1 ms | 0.1 ms |
| --- | --- | --- |
| isostable beats mean-centered Hilbert | 36 of 36 | 36 of 36 |
| isostable beats FP-centered Hilbert | 33 of 36 | 32 of 36 |
| mean difference to mean-centered Hilbert, points | -17.0 | -21.3 |
| p on single trials | 9e-52 | 3e-93 |
| p on condition means | 0.18 | 0.045 |

The difference is larger at 0.1 ms, mostly for patient 1 (-30.6 points instead of -18.9). We haven't looked into why, and we haven't run
the other two comparisons at 0.1 ms.

**The runs:** December 26 and 27, 2026, in double precision. Trials use seeds 100 to 129, the search for the best phase 200 and 201, the
fields 300. The model, the fields, the controllers and the statistics are the code here; since the runs, only comments, file
locations and a setting for the thread count have changed. The quick comparison takes
about 40 minutes of processor time at 1 ms, the full one almost 4 hours:

```python
from adapters.duchet2021_panels import experiment

config = {
    "part": "quick",   # or "full"; or "locked", with "b": [-5]
    "patients": [1, 5, 6], "b": [-5, 0.1, 5, 10],
    "dt_s": 0.001, "hilbert_dt_s": 0.001, "lookahead_dt_s": 0.001,   # for 0.1 ms: 0.0001, 0.0001, 0.001
    "trial_s": 5000.0, "trials": 30, "field_seed": 300, "phase_seeds": [200, 201], "region_periods": 1000,
    "rtol": 1e-10, "atol": 1e-13, "threads": 4, "cache_dir": "runs/duchet2021",
}
out = experiment(config, seed=100)["features"]
print(dict(zip(out["x"], out["y"])))
```

`isostable_better` is the count, `p_method` the p-value on single trials and `p_method_condition_means` the one on condition means.

## What we didn't find, and chose ourselves

- **The region of phase space** the fields cover: the box that one unstimulated run of 1000 periods visits.
- **The rows of the statistics:** single trials, with the condition means beside them.
- **Power.** We use the whole record's periodogram, mean removed: its variance.
- **Pulses between bins.** A pulse isn't a whole number of bins, so we interpolate the amplitude field.
- **Algorithm 1's trajectories.** Euler steps at the controller's step; off the grid, the closest bin.
- **The start.** Runs start at the fixed point.
- **The full isostable estimate.** Runge-Kutta (4,5) on the distance to the fixed point, rescaled so that it doesn't shrink, with
  tolerances of 1e-10 and 1e-13.
- **Eq. 5 at the first step of a cycle:** its limit. With the tracker above, no run gets there.
- **Energy.** We didn't find how it's defined, so the comparison with 130 Hz stimulation isn't built.

## Files

| File | Holds |
| --- | --- |
| `params.py` | what Eq. 1 needs, all of it required, and the settings printed in the 2021 paper |
| `similar_work.py` | the three patient fits and the tracker's settings, from the 2020 paper |
| `model.py` | Eq. 1, its Jacobian and fixed point, Euler-Maruyama steps |
| `controlled.py` | `DuchetPlant`, the shared `Plant` interface: signals `E` and `I`, pulses that raise E |
| `toy.py` | made-up parameters for tests. They model nobody: never report a result from them |

The rest of the method is outside the plant, and works on any model with a stable focus in the plane:

- [`adapters/amplitude_fields.py`](../../../adapters/amplitude_fields.py): isostable amplitude (Eq. 4, full and quick), Hilbert amplitude
  fields, response fields, Algorithm 1;
- [`controllers/essential_tremor/duchet2021/`](../../../controllers/essential_tremor/duchet2021/README.md): the strategy (Algorithm 2, Eq. 5)
  and the phase-locked pulses it's compared with;
- [`adapters/duchet2021_experiment.py`](../../../adapters/duchet2021_experiment.py): the comparisons, on a compiled loop
  (`adapters/duchet2021_fast.py`) that gives the same pulses as the plant and controllers, with the statistics of Eq. 6
  (`adapters/mixed_model.py`);
- [`adapters/duchet2021_panels.py`](../../../adapters/duchet2021_panels.py): how the pieces fit together.

Tests: `test_duchet2021.py` here, and `test_amplitude_fields.py`, `test_duchet2021_phase_space.py`, `test_duchet2021_fast.py` and
`test_mixed_model.py` in `tests/`. They check the code on cases with a known answer and on short runs, not the paper's results.
