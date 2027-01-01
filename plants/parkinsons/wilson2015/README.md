# plants/parkinsons/wilson2015

> **in progress. a difference here may well be ours, not the paper's.**

**Where it stands: being checked.** With the paper and similar work, we pass [18 of our 27 checks](#how-it-compares-so-far) so far.

The noisy, pulsed populations of Wilson & Moehlis (2015), "Clustered Desynchronization from High-Frequency Deep Brain
Stimulation" (PLOS Comput Biol 11(12):e1004673, [doi](https://doi.org/10.1371/journal.pcbi.1004673), CC BY 4.0), and their
phase reduction. The paper's idea: regular DBS pulses plus a little noise split a population of identical neurons into a few
groups of nearly equal size. Each neuron stays locked to the pulses, while the population as a whole falls out of step. We
haven't opened the authors' code.

| File | Holds |
| --- | --- |
| `params.py` | both neurons' constants, the pulse shapes and the synapse, each with its source |
| `neurons.py` | the neurons, their cycles, the response to a pulse (`f`) and to noise (`Z`), and noisy populations with a shared sine input or synapses |
| `phase.py` | the map from pulse to pulse, the conditions for m equal clusters, the noisy map as a matrix, its steady state, settling time, Lyapunov exponent and cluster shares, for any response curves |
| `toy.py` | made-up curves for tests. They stand for no neuron: never report a result from them |

`adapters/wilson2015_panels.py` runs the comparisons below. There's no shared `Plant` interface yet: the pulses here run on a fixed
schedule, and we didn't find a signal in the paper that a controller would read.

```python
from plants.parkinsons.wilson2015 import HODGKIN_HUXLEY, clusters, cycle, pulse_curve

neuron = cycle(HODGKIN_HUXLEY)                # its regular firing, without pulses or noise
f = pulse_curve(neuron, S=8.0)                # how one pulse of 8 uA/uF shifts its phase
print(clusters(f, neuron.rate_hz / 170, 5))   # clusters guaranteed at 170 Hz, up to 5; None if none
```

## What came from similar work

The paper points to two earlier papers for its neurons' equations. Neither is open to AI tools, so we haven't read them.
These settings come from other open papers (all CC BY 4.0) that use the same cells. **They're our best guesses, not something the paper states:**

| Setting | Where we got it |
| --- | --- |
| Hodgkin-Huxley neuron: both equations and every constant | Rajabi, Gibou & Moehlis (2025), Eqs. 1-11: a later paper from the same group |
| thalamic neuron: the currents and gates | Spiliotis et al. (2022), Alavi et al. (2022) and Yuan & Li (2022) |
| thalamic neuron: `g_L` 0.05, `g_Na` 3, `g_T` 5, `E_L` -70, `E_Na` 50, `E_T` 0 | Spiliotis et al. (2022), Table 2, and Alavi et al. (2022), Table 4 |
| thalamic neuron: `g_K` 5, `E_K` -90 | Spiliotis et al. (2022) only |
| thalamic neuron: the slow gate's time constant, `tau_r = 28 + exp(-(V + 25)/10.5)` ms | Alavi et al. (2022). `THALAMIC_FAST_R` uses 0.4 times that, after Yuan & Li (2022) |
| a third check of the thalamic neuron: a period of 8.395 ms at 5 uA/cm² | Wilson & Moehlis (2014) |

From the paper itself: the capacitance, baseline currents, pulse shapes and strengths, noise strengths, the synapse, and the
theory in `phase.py`.

## What we couldn't find, and what we chose

| Open | We use | Also available |
| --- | --- | --- |
| the time unit of the noise strength | ms, so `eps` is in mV per √ms | |
| the integrator and step | RK4 at 0.01 ms for one neuron, Heun at 0.02 ms for populations | `dt` |
| how long a run is, and how it starts | 10 s of pulses, from random phases | `total_ms`, `start="sync"` |
| what counts as a spike | V rising through -20 mV after having been below -50 mV | |
| the phase of a noisy neuron | let it run on alone, and time its next spike | |
| how `Z` was found | the lasting shift after a 0.01 mV step | |
| how to cut a histogram into clusters | at the lowest point between peaks, after light smoothing (`trough_shares`) | |
| the number of phase bins | 800 for the thalamic Lyapunov exponents, 400 for the rest | `M` |

Three more choices:

- **The response to a pulse, `f`,** is timed from the next spike. That leaves a small step at phase 0. `spikes=12` times the
  12th spike instead.
- **The pulse's positive part comes first,** as Fig. 1 draws it.
- **The synaptic current** is added, as in Eq. 9. A negative `K` subtracts it.

## How it compares so far

We wrote down what counts as a match before these runs, from numbers printed in the text and captions. Nothing was tuned to pass.

| What | Checks passed |
| --- | --- |
| The neurons' rates and one period | 3 of 3 |
| Number of clusters from the theory | 5 of 10 |
| Sign of the Lyapunov exponent | 3 of 5 |
| Shares per cluster, thalamic neurons (Fig. 2) | 3 of 3 |
| The same with a shared sine input (Fig. 7) | 1 of 2 |
| The same with synapses (Fig. 8) | 0 of 1 |
| Shares per cluster, Hodgkin-Huxley neurons (Fig. 11) | 3 of 3 |
| **All** | **18 of 27** |

**The neurons.** Hodgkin-Huxley: 84.7 Hz in the paper, 84.41 Hz here. Thalamic: 60 Hz and 60.03 Hz. The period at 5 uA/cm²: 8.395 ms in the
2014 paper, 8.396 ms here. We allowed 0.5 Hz, 1 Hz and 0.05 ms. The faster `tau_r` passes too, with 60.34 Hz and 8.387 ms.

**Number of clusters.** The paper gives three conditions that together guarantee m equal clusters when the noise is small. Our
check asked for all three. The third is that the map from pulse to pulse is monotonic (it never turns back).

| Neuron | Strength (uA/uF), rate | Paper | Our stable points, all on one orbit | Monotonic | Check |
| --- | --- | --- | --- | --- | --- |
| thalamic | 110, 63 Hz | 1 | 1 | no | missed |
| thalamic | 110, 83 Hz | 4 | 4 | no | missed |
| thalamic | 110, 94 Hz | 3 | 3 | no | missed |
| thalamic | 110, 120 Hz | 2 | 2 | no | missed |
| thalamic | 50, 119 Hz | 2 | 2 | yes | passed |
| thalamic | 50, 180 Hz | 3 | 3 | yes | passed |
| thalamic | 200, 180 Hz | 2 | none | no | missed |
| Hodgkin-Huxley | 10, 127 Hz | 3 | 3 | yes | passed |
| Hodgkin-Huxley | 10, 175 Hz | 2 | 2 | yes | passed |
| Hodgkin-Huxley | 10, 260 Hz | 3 | 3 | yes | passed |

- **The score is 5 of 10. You may also see 9 of 10, and that isn't the score.** After seeing the result, we counted again without the
  monotonic condition, and nine settings had the paper's number. The paper also has wider conditions (3a to 3d) that don't need a monotonic
  map, so our check asked for more than the paper does. `phase.py` doesn't test those yet. We counted this way only afterwards, so the score
  stays as it was.
- **Two other choices, planned before the runs, also give 9 of 10:** the faster `tau_r`, and timing the 12th spike. They don't replace the score either.
- **The last thalamic setting** takes its 2 from Fig. 8, where the neurons have synapses. Our check looks at one neuron without them.

**Lyapunov exponent.** Above zero, small differences between neurons grow.

| Setting | Paper | Ours | Check |
| --- | --- | --- | --- |
| thalamic, 208 uA/uF, 120 Hz | positive | -0.0002 (-0.023 with half the phase bins) | missed |
| thalamic, 206 uA/uF, 290 Hz | positive | -0.026 (-0.031 with half the bins) | missed |
| thalamic, 50 uA/uF, 119 Hz | negative | -0.20 | passed |
| thalamic, 50 uA/uF, 180 Hz | negative | -0.14 | passed |
| Hodgkin-Huxley, largest over 1 to 23 uA/uF and 60 to 300 Hz | never positive | 0.0003 (we allowed 0.001) | passed |

The paper calls the positive regions very narrow. We tried one point in each, so this doesn't settle it, and the first value still moves
with the number of bins.

**Shares per cluster.** 1000 noisy neurons, seeds 10, 11 and 12. A check passes if, on all three seeds, the number of clusters is
right and every share, sorted by size, is within 0.05 of the paper's. The last columns give the largest gap on each seed.

| Setting | Paper | Gap, seed 10 | 11 | 12 | Check |
| --- | --- | --- | --- | --- | --- |
| Fig. 2, 83 Hz | 0.27, 0.25, 0.25, 0.23 | 0.010 | 0.004 | 0.014 | passed |
| Fig. 2, 94 Hz | 0.34, 0.33, 0.33 | 0.019 | 0.026 | 0.028 | passed |
| Fig. 2, 120 Hz | 0.52, 0.48 | 0.001 | 0.012 | 0.017 | passed |
| Fig. 7, 94 Hz | 0.35, 0.33, 0.32 | 0.059 | 0.039 | 0.048 | missed |
| Fig. 7, 83 Hz | 0.26, 0.26, 0.25, 0.23 | 0.008 | 0.009 | 0.008 | passed |
| Fig. 8, 180 Hz | two, nearly equal | one group | 0.58 and 0.42 | one group | missed |
| Fig. 11, 127 Hz | 0.34, 0.33, 0.33 | 0.021 | 0.004 | 0.011 | passed |
| Fig. 11, 175 Hz | 0.51, 0.49 | 0.005 | 0.003 | 0.003 | passed |
| Fig. 11, 260 Hz | 0.34, 0.33, 0.33 | 0.008 | 0.017 | 0.006 | passed |

- **These mostly test the number of clusters.** Exactly equal shares would always pass, and starting from random phases helps.
- **Fig. 8 needs care.** We pool 50 snapshots, one every second pulse. Here our neurons fire on every third pulse, so one group shows up at three
  phases in turn, and the saved output says three clusters. We worked out the groups in the table from the saved shares afterwards. The check is
  missed either way.
- **Ten seconds may be short.** At 94 Hz in Fig. 2 the theory gives a settling time of about 5 s, and at 120 Hz about 500 s.

**Other choices we planned before the runs.** They don't change the score.

| Choice | What changes |
| --- | --- |
| faster `tau_r` (`THALAMIC_FAST_R`) | neurons 3 of 3, clusters 9 of 10, Lyapunov 3 of 5, Fig. 2 2 of 3, Fig. 7 1 of 2, Fig. 8 0 of 1 |
| timing the 12th spike | clusters 9 of 10 |
| every neuron starting in step (seed 10 only) | Fig. 11 passes all three; Fig. 2 passes at 83 and 120 Hz, and misses at 94 Hz (gap 0.154) |

One more planned choice, about the synapses, comes closer on Fig. 8 but still misses it on all three seeds.

**Settings.** `adapters/wilson2015_panels.py`, float64, with `{"tau_r_scale": 1.0, "method": "next", "M": 800, "total_ms": 10000, "start":
"uniform", "syn_sign": 1}`; each comparison reads the ones it needs. Only the shares use a seed. The runs are from december 25 and 26, 2026.
One population of 1000 neurons takes about two minutes on one processor core.

## You could help by

- reading the two earlier papers that define these neurons, and telling us whether the settings above match. They're cited in the paper's
  text right after Eq. 1 and Eq. 10;
- mapping the Lyapunov exponent around the two positive points, instead of at one point each.

## Tests

`test_wilson2015.py`, `test_neurons.py` and `tests/test_wilson2015_panels.py` check the code on cases with a known answer, made-up curves and
currents the paper doesn't use, not the paper's results:

```bash
uv run pytest -q plants/parkinsons/wilson2015 tests/test_wilson2015_panels.py
```
