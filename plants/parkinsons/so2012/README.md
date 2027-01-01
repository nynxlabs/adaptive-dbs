# plants/parkinsons/so2012

> **in progress. a difference here may well be ours, not the paper's.**

Single spiking cells: 100 each in the STN, GPe, GPi and thalamus, healthy or parkinsonian. The thalamus has to pass on pulses that come
from the cortex, and the **error index** counts how often it gets one wrong. Stimulation or a lesion can reach any share of the STN, GPe
and GPi, which is how the paper tells the cells next to an electrode from the fibers passing by it. From So, Kent & Grill (2012), "Relative
contributions of local cell and passing fiber activation and silencing to changes in thalamic fidelity during deep brain stimulation and
lesioning: a computational modeling study" (J Comput Neurosci 32:499, [doi](https://doi.org/10.1007/s10827-011-0366-4)).

**State: being checked.** Everything here is written in our own words and code, from facts in the authors' manuscript on
[PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC3288232/), and this is how far we got. We haven't looked for or opened any code for it.

## Scores so far

We wrote the checks down before the runs, from numbers and statements in the text, tables and captions. None comes from reading a plot. How
close is close enough was our choice: 20% for a firing rate, 0.05 for the error index.

One setting matters a lot here: the power of the thalamic cell's potassium current, `g_K [0.75 (1 - h)] (v - E_K)`. We ran both options.

| `th_k_fourth` | The bracket | The thalamic cell on its own, under a steady current of 1 to 8 uA/cm² | Single cells | Network |
| --- | --- | --- | --- | --- |
| `False`, our default | to the first power | doesn't fire | 4 of 7 | **4 of 12** |
| `True` | to the fourth power, our change | fires 33 to 160 times a second, faster with more current | 6 of 7 | 6 of 12 |

**The network.** Each number is the mean of 20 simulations of 10 s, as in the paper. An index of 1 is one error for every pulse from the
cortex. The thalamus feeds nothing back, so the other areas' rates are the same with both options.

| | Paper | Healthy | Parkinsonian | Parkinsonian, STN stimulated at 130 Hz |
| --- | --- | --- | --- | --- |
| STN, spikes/s | 10 healthy; up in Parkinson's, and up again with DBS | 19.6 | 13.3 | 130 |
| GPe, spikes/s | 70 healthy; down, then up | 294 | 131 | 287 |
| GPi, spikes/s | 80 healthy; up, then up | 385 | 273 | 506 |
| error index, `False` | 0.33 in Parkinson's, lower with DBS | 1.00 | 1.03 | 1.00 |
| error index, `True` | the same | 0.87 | 1.19 | 0.90 |

- **Missed with both:** the three healthy rates, the rise of the STN and GPi in Parkinson's, and the size of the error index there. `True` passes the
  other two checks on the index, that it goes up in Parkinson's and down with DBS, each by at least 0.05. `False` misses them: both of its changes are about 0.03.
- **Passed with both:** the GPe slows down in Parkinson's, and all three areas speed up with DBS.
- **Our GPe and GPi cells fire four to five times too fast,** and the thalamus misses nearly every pulse, also when healthy. On its own, our GP cell
  already fires 521 times a second at 18 uA/cm². We're still looking for why.
- **A later try got closer, and isn't here yet.** With one more change of ours, the healthy GPe and GPi fire at 80 and 102 spikes/s, or at 56 and 68,
  depending on its size, and 6 or 8 of the 12 network checks pass. The thalamus then passes on nearly every pulse in Parkinson's too, so the
  checks on the error index still miss.

**Single cells.** The STN cell fires 2.2 times a second without any current (the paper says 2), and the thalamic and GP cells stay silent, as they should. The
GP cell fires faster with more current, but that flattens off a little more than we allowed, with both options. The last two checks ask the thalamic cell to fire
faster with more current and to flatten off: `True` passes both, and `False` neither.

**Not run yet:** stimulation at other frequencies (Fig. 7), the activation the paper took from monkeys and from four electrode contacts (Figs. 8 and 10), and local
cells against passing fibers (Figs. 9 and 11 to 13), 29 checks in all. They wait until the healthy rates and the rise
of the errors pass. Their code is in the panels file.

The runs are from December 25, 2026, in double precision, on seed 0. To repeat the network runs (about 20 minutes of processor time for each option):

```bash
uv run python -c "
from adapters.so2012_panels import network
t = network(dict(n_sims=20, run_s=10.0, th_k_fourth=False, workers=8), seed=0)['features']
print(*zip(t['x'], t['y']), sep='\n')"
```

## Try it

```python
from adapters.interface import StimCommand
from plants.parkinsons.so2012 import SoPlant

plant = SoPlant({"state": "pd", "targets": {"stn": 1.0}}, seed=0)
plant.reset()
r = plant.step(1.0, StimCommand(on=True, frequency_hz=130.0, amplitude=300.0))
errors, inputs = (r.observation.values[k].sum() for k in ("th_errors", "smc_inputs"))
print("error index", errors / inputs)
```

| Config | Default | Meaning |
| --- | --- | --- |
| `state` | `"pd"` | `"healthy"` or `"pd"`: only the bias currents differ |
| `n_cells` | 100 | cells per population. The paper found the same trends with 10 |
| `targets` | `{"stn": 1.0}` | share of each population the pulses reach, picked by the seed |
| `lesion` | `{}` | share of each population silenced, picked by the seed |
| `step_ms` | 100 | control step |
| `lead_in_ms` | 0 | time simulated before time 0 |
| `bias`, `kick`, `wiring`, `th_k_fourth`, `smc_draw` | see below | our choices |

It has the shared `Plant` interface. A controller sets frequency, amplitude, pulse width and on/off. It can read firing rates, thalamic errors and scored
inputs each step, and the mean synaptic variable of the STN, GPe and GPi 1,000 times a second. Those last three are our addition, for controllers that read a rhythm.

## What we chose ourselves

| | Ours | Also available |
| --- | --- | --- |
| which two neighbors a cell connects to | j and j + 1 on a ring; j - 1 and j + 1 within the GPe, so no cell inhibits itself | `wiring`: `"symmetric"`, `"random"` |
| starting state | voltages at random from -70 to -50 mV, gates at steady state, calcium and synapses at 0. No noise. This is all that sets the cells of a group apart | `lead_in_ms` |
| bias currents | Table 5 | `bias="table6"`: 1 uA/cm² more in the GPe and GPi |
| how a spike drives the STN's and GPi's synapses, `z' = 0.234 u - 0.4 z - 0.04 S` | z jumps by 0.234 when the sending cell crosses -10 mV | `kick`: `"euler_step"` holds u at 1 for one 0.01 ms step, which is 100 times weaker; `"while_above"` for as long as the cell stays above -10 mV |
| input from the GPe to the GPe and GPi | inhibits, like its other connection | |
| what counts as an error | a pulse is missed if no spike follows within 25 ms, and a burst if more than one does. Every other thalamic spike is one error | the panels also count a run of stray spikes as one |
| timing of the cortical pulses | each gap is 1000 / f, with f drawn at random around 14 Hz. That makes 13.44 pulses a second on average | `smc_draw="interval"` draws the gap instead, for 14 a second |
| lesions | a silenced cell sends nothing to any target | |
| when stimulation and lesions are on | the whole run | |
| limits on what a controller may ask for | 1 to 250 Hz, 0 to 600 uA/cm², 0.05 to 1 ms | |

Except for the thalamic current, we haven't compared these options in the network yet.

## Files

| File | Holds |
| --- | --- |
| `params.py` | every constant, and where it is in the paper |
| `model.py` | the equations, the wiring and the integrator, compiled with numba (`Network`, `single_cell`) |
| `controlled.py` | `SoPlant`, the cortical input and the error count |

[`adapters/so2012_panels.py`](../../../adapters/so2012_panels.py) runs the comparisons. Tests: `test_so2012.py` here. They check the code (the equations against a
second writing, each synapse, the scoring), not the paper's results.
