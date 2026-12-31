# plants/parkinsons/moehlis2026

**In progress. A difference here may well be ours, not the paper's.**

**Where it stands: being checked.** Going off the paper and its supplement, this is
[how far we got](#how-it-compares-so-far).

The neurons of Moehlis, Zimet & Rajabi (2026), "Optimal chaotic desynchronization of neural populations with
charge-balance and magnitude constraints" (Front Control Eng 7:1988350,
[doi](https://doi.org/10.3389/fcteg.2026.1988350), CC BY 4.0). The paper looks for the cheapest stimulus that drives
synchronized neurons apart, stays within a size limit and leaves no net charge behind. Built from the paper and its
supplement; we haven't opened its authors' code. These are generic oscillating neurons: Parkinson's disease is the
paper's motivation, and nothing in the model is fitted to it.

| File | Holds |
| --- | --- |
| `params.py` | the population's constants, with their place in the paper |
| `neurons.py` | the reduced Hodgkin-Huxley neuron (V, n), its cycle and its phase response curve |
| `pairs.py` | two phase neurons under one repeated stimulus |
| `population.py` | N noisy neurons with equal, uneven or missing electrical coupling, uneven currents, or chemical synapses |
| `controlled.py` | `MoehlisPlant`, the population behind the shared `Plant` interface |

The stimulus is a waveform: a controller sets a signed `amplitude` (uA/cm²) every 0.05 ms and reads `mean_v`. It comes
from [controllers/parkinsons/moehlis2026](../../../controllers/parkinsons/moehlis2026/README.md), and
`adapters/moehlis2026_panels.py` runs both.

The neuron is the one in the group's 2025 paper, with the same constants, so its code, the pairs, the phase, the order
parameter and the `Plant` wrapper come from [zimet2025](../zimet2025/README.md). The uneven networks, currents and
synapses are here.

```python
from adapters.interface import SignalNeed
from adapters.pairing import Adapter
from controllers.parkinsons.moehlis2026 import charge_balanced_stimulus
from controllers.parkinsons.zimet2025 import EventTriggeredStimulus, staircase
from plants.parkinsons.moehlis2026 import AMPLITUDE_UNITS, MEAN_V, MoehlisPlant, PopulationConfig, cycle

best = charge_balanced_stimulus(cycle().phase_response(), beta=9.0, u_max=0.5)
controller = EventTriggeredStimulus(staircase(best.u, best.duration_ms, 0.05), signal=SignalNeed(MEAN_V, "mV"),
                                    threshold=-30.0, amplitude_units=AMPLITUDE_UNITS, control_period_s=5e-5,
                                    trigger="crossing")
trace = Adapter(controller, MoehlisPlant(PopulationConfig(alpha_sd_share=0.2), max_current=0.5)).run(0.35, seed=0)
```

## What we couldn't find in the paper, and what we chose

| Open | We use | Also available |
| --- | --- | --- |
| how "intensity D" sets the noise | white noise of intensity 2D: `sqrt(2 D dt) N(0,1)` per step | `noise="intensity_d"`, `"per_step"` |
| the population's integrator and step | Euler-Maruyama, 0.01 ms | `dt_ms` |
| which way the voltage crosses the threshold | upwards, so starting above it doesn't count | `trigger="above"` |
| the population's beta | 9, the value for the paper's charge-balanced pairs | any `beta` |
| whether coupling is the same both ways | yes | `symmetric=False` |
| whether uneven currents are drawn once or per run | once | `redraw_currents` in the panel's settings |
| synapses at the start | closed | |
| the shooting method's first guess | a scan, then the cheapest solution | |
| which voltage maxima are spikes | those above 0 mV | |

One thing we do differently on purpose: the paper solves for the stimulus with `ode45` at tight tolerances, and we use RK4 with
4000 steps a cycle. Twice the steps moves the pair results
below by less than 0.0001.

The supplement also has the four-variable Hodgkin-Huxley model. We didn't find a result that uses it, so it isn't here;
`zimet2025` has one.

## How it compares so far

We wrote down what counts as a match before any run, from numbers printed in the text and tables. Nothing was tuned
to pass.

| What | Checks passed |
| --- | --- |
| Neuron pairs (Table 1, Figs. 2-3) | 21 of 21 |
| Populations (Table 2, Figs. 4-8) | 12 of 19 |

**Pairs.** What it costs to leave no net charge behind. For each limit, `Λ` is how fast a small difference grows, and the
energy is ∫u² dt over one cycle, with charge balance and without it at the same `Λ`. We allowed 1% on each number.
Each cell is the paper's value / ours:

| `u_max` | `Λ` | energy, balanced | energy, not balanced | `beta`, not balanced |
| --- | --- | --- | --- | --- |
| no limit | 0.209 / 0.2077 | 11.224 / 11.163 | 10.793 / 10.739 | 8.3637 / 8.3695 |
| 1.5 | 0.166 / 0.1654 | 7.299 / 7.282 | 7.069 / 7.054 | 8.0491 / 8.0593 |
| 0.5 | 0.0611 / 0.0609 | 1.227 / 1.224 | 1.183 / 1.181 | 7.3105 / 7.3185 |

**Populations.** Energy over 350 ms with `u_max` 0.5, mean ± standard deviation over 100 noise runs. Our mean energies are 10
to 25% lower than the paper's so far, and we don't know why yet. All six standard deviations pass.

| Population | Paper | Ours | Ours, `trigger="above"` | Ours, `noise="intensity_d"` |
| --- | --- | --- | --- | --- |
| identical neurons, equal coupling | 17.8 ± 1.6 | 15.5 ± 1.8 | 17.2 ± 2.0 | 22.4 ± 1.0 |
| uneven coupling (Het1) | 17.7 ± 1.7 | 15.6 ± 1.8 | 17.3 ± 1.8 | 22.4 ± 1.1 |
| uneven coupling, 20% missing (Het2) | 17.4 ± 1.7 | 15.7 ± 1.8 | 17.3 ± 1.9 | 22.4 ± 1.1 |
| uneven currents, SD 0.1 | 17.1 ± 1.9 | 15.1 ± 1.8 | 16.5 ± 1.9 | 22.2 ± 1.1 |
| uneven currents, SD 0.2 | 16.5 ± 1.8 | 13.6 ± 1.9 | 15.0 ± 1.9 | 20.7 ± 1.3 |
| uneven currents, SD 0.3 | 15.1 ± 2.0 | 11.4 ± 2.3 | 12.6 ± 2.3 | 18.1 ± 1.3 |

- **The score is the one from the choices we made first.** The last two columns change one of them each, and we picked them
  after seeing the first result. They show how much rests on our choices, and don't change the score.
- **Drawing new currents for every run**, also picked afterwards, moves the last three rows to 15.0, 14.2 and 11.6.
- **Synchrony R** (1 = all in step), averaged over 100 to 350 ms: 0.88 without stimulation and 0.74 with it. The paper gives about
  0.6 to 0.8 with it.
- **1000 neurons:** 14.7 ± 0.8 over five runs. We counted that as similar to 100 neurons.
- **Chemical synapses:** stimulation lowers R from 0.88 to 0.83. That passes one check and misses the other, a bound of 0.8 that we
  set ourselves; we found no number for it in the text.

**Settings.** `adapters/moehlis2026_panels.py`, float64. Pairs: `{"beta": 9.0, "u_max": [None, 1.5, 0.5], "phi0": 0.001,
"cycles": 4, "steps": 4000}`, nothing random. Population: `beta` 9, `u_max` 0.5, 4000 steps, threshold -30 mV, `trigger="crossing"`,
0.05 ms hold, 350 ms, `noise="intensity_2d"`, `dt_ms` 0.01, `draw_seed` 0, seed 1 (random streams 1000 to 1099, the same for every
row). Het1 is
`alpha_sd_share=0.2`; Het2 is `alpha=0.05, alpha_sd_share=0.2, missing_share=0.2`; the last three rows are `i_b_sd` 0.1, 0.2 and
0.3. The runs are from december 26, 2026. Since then the code moved onto `zimet2025`'s: on short made-up runs the
two versions give the same output to the last digit, apart from `staircase`, which now trims rounding of about 1e-14.

## Tests

`test_moehlis2026.py`, `tests/test_moehlis2026_controller.py` and `tests/test_moehlis2026_panels.py` check the code, not the
paper's results:

```bash
uv run pytest -q plants/parkinsons/moehlis2026 tests/test_moehlis2026_controller.py tests/test_moehlis2026_panels.py
```
