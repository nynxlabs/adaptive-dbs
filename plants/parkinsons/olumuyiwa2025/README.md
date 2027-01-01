# plants/parkinsons/olumuyiwa2025

> **in progress. a difference here may well be ours, not the paper's.**

The network of Olumuyiwa & Kumar (2025), ACC 2025 ([doi](https://doi.org/10.23919/acc63710.2025.11107763)): 400 spiking cells that excite
and 100 that inhibit, wired at random. The synapses from the first group to the second learn from the order in which cells fire, so the
network can settle in step or out of step. The paper moves it from one to the other with pulses that force that order, and has a
controller that sets their strength. It's a general network, not a basal ganglia circuit: Parkinson's is one of the conditions the
paper is about.

It's in our own code and words, from the NIH author manuscript ([PMC13179481](https://pmc.ncbi.nlm.nih.gov/articles/PMC13179481/)) alone, which we
read for facts only. We haven't opened any code for it.

**State: being checked.** Only the network without pulses has been run: [7 of our 8 checks pass for Fig. 3, and 3 of 9 for
Fig. 4](#scores-so-far). Nothing with pulses or [its controller](../../../controllers/parkinsons/olumuyiwa2025/README.md) has been compared yet.

## Scores so far

We wrote the checks down before the first run, from the paper's text and captions. None comes from reading a plot. A check passes only if
it passes on every seed (0 to 9 for Fig. 3, 0 to 4 for Fig. 4). A seed changes the wiring, the weights, the starting voltages and the noise.

"In step" means an order parameter of the inhibitory cells of at least 0.5, where 1 is perfect step. The paper uses an order parameter
too, but how we compute it and the 0.5 are ours. J is the strength from the excitatory to the inhibitory cells. We run 25
values, 20 to 500 mV.

**Fig. 3, learning off: 7 of 8.** As the weight grows, the excitatory cells slow down, the inhibitory ones speed up, and the rhythm gets stronger in
both. The rhythm is at 28 Hz at a mean weight of 100 mV (the paper's text has 28 to 33), and the cells are out of step at 20 mV. The
miss: at 100 mV the paper's network is in step, and ours isn't on any of the ten seeds (0.29, median).

**Fig. 4, learning on: 3 of 9.** With J = 300 mV, where the text gives numbers:

| Check | Paper's text | Ours, median | Seeds that pass |
| --- | --- | --- | --- |
| excitatory rate | 24.69 Hz, within 10% | 18.96 Hz | **0 of 5** |
| inhibitory rate | 53.76 Hz, within 10% | 35.92 Hz | **0 of 5** |
| rhythm of each group (two checks) | 29 Hz, within 2 Hz | 27 Hz, from 26 to 27 | **3 of 5** each |

Over all the values of J:

| Check | Ours | Seeds that pass |
| --- | --- | --- |
| out of step up to 100 mV | at 100 mV it's in step already, on every seed | **0 of 5** |
| in step above 100 mV | yes | 5 of 5 |
| in step, the excitatory cells fire more slowly | yes | 5 of 5 |
| in step, the inhibitory cells fire faster | yes | 5 of 5 |
| the mean weight has settled, within 5 mV | not yet at 80 mV, right beside the switch | **1 of 5** |

We're still looking for why the rates differ. What we know about our side:

- **The inhibitory rate stays at 36 to 37 Hz with every option we tried.** We ran three other options beside the one we score, on the same
  seeds, and chose them before the first run. None replaces our score, whatever it gives:

  | Option | Fig. 3 | Fig. 4 |
  | --- | --- | --- |
  | `noise="per_step"`: noise about a third the size | 6 of 8 | 5 of 9 |
  | `w_ei_start="uniform"`: learning starts from weights spread between 0.001 and 1 | what we score | 3 of 9 |
  | `trace_jump="a0_over_tau"`: each spike teaches about 20 times less | no effect | 3 of 9 |

- **With `per_step`, one Fig. 3 miss is about our measure.** It's in step at 100 mV, which our scored option isn't. But at 20 mV so few inhibitory
  cells fire that on nine of ten seeds there's no order parameter to compute, and we count that as a miss.
- **Where the network falls into step depends on how the weights start:** between 80 and 100 mV from weights of 1, and between 160 and
  180 mV from spread-out ones.
- **With the smaller `a0_over_tau` steps, 200 s is too short** for the weights to settle, so that row says little about where they end up.
- **The code has had a second look.** An AI agent that hadn't worked on it compared the network, the learning rule and the measures with the
  paper's text before the runs, and found no mistake.

**Not run yet:** Figs. 5, 7 and 8, with pulses. They wait for the distance between cells, below. Their code is in the panels file, and
so far it has only been tested to run. Fig. 6 isn't built.

The runs are from December 25 and 26, 2026, in double precision. To repeat both figures for one seed (about 10 minutes of processor time,
most of it Fig. 4):

```bash
uv run python -c "
from adapters import olumuyiwa2025_panels as p
for panel, start in ((p.fig3, 'uniform'), (p.fig4, 'table')):
    t = panel(dict(noise='white', w_ei_start=start, trace_jump='a0'), seed=0)['features']
    print(*zip(t['x'], t['y']), sep='\n')"
```

## Try it

```python
from plants.parkinsons.olumuyiwa2025 import Network, Readings
from plants.parkinsons.olumuyiwa2025.analysis import mean_rate, order_parameter

net = Network(300.0, Readings(), seed=0)      # J = 300 mV, learning on
net.advance(20_000)                           # 2 s, in steps of 0.1 ms
spikes, weight_mv = net.advance(10_000)       # 1 s: (step, cell) of each spike, and the mean weight every 100 ms
print(mean_rate(spikes, "I", 10_000), order_parameter(spikes, "I", 10_000))
```

A simulated second takes about 0.1 seconds on one processor core.

`OlumuyiwaPlant` gives it the shared `Plant` interface, for controllers. One step is one cycle: 5 s with pulses, then 1 s without, in which the
rates are measured. You choose how the pulses reach the cells (`Stimulation`), and we fill in none of it.

A negative amplitude reverses both pulse trains. `StimState.delivering`, and the time-on and while-on metrics built on it, count a negative
amplitude as off, so don't use those here. Each pulse is reported as 2 ms wide with either `width_is`, and the energy metric uses that
width. With `phase`, the current flows for 4 ms in all, 2 ms each way, so the metric counts one phase.

## What we didn't find, and chose ourselves

| | Ours |
| --- | --- |
| **distance between neighbouring cells on the grid**, which sets how far the pulses reach (Eq. 11) | **no default, you give it.** At a distance of 1, 5 excitatory cells and 1 inhibitory cell get more than a tenth of the largest amplitude. At 0.05, all the excitatory ones do |
| how the noise enters each time step | as white noise in continuous time, separate for each cell |
| starting voltages, synapses | at random between reset and threshold; at zero |
| a pause after each spike | none |
| how long the learning runs are | 200 s, and we measure the last 20 |
| how the order parameter is computed | each cell's phase grows evenly from one spike to its next |
| what epsilon in Table I is for | we don't use it |

And where we picked one way to read it:

| | Ours |
| --- | --- |
| centre of the grid | no default: `formula`, sqrt(0.5 N) + 1 on both axes, or `middle`, the cell in the middle |
| the 2 ms pulse width | no default: the length of each `phase`, or of the whole `pulse` |
| starting weights from the excitatory to the inhibitory cells | 1 in Fig. 4 (`w_ei_start="table"`, the default), and spread evenly between 0.001 and 1 in Fig. 3 (`"uniform"`, which you have to ask for) |
| learning | an inhibitory spike after an excitatory one strengthens the synapse, with a 20 ms memory. The other order weakens it, with 22 ms. All pairs count |
| what a spike adds to its memory | A_0 |
| weight limits, 10 and 250 mV | each synapse stays within them |
| inhibition | subtracted |
| synaptic delay | a spike arrives 5 ms after it's fired, with the weight of that moment |
| power spectrum | Welch's method with 1 s windows. The paper uses MATLAB's `pspectrum`, so we compare only frequencies and directions, not power |

## Files

| File | Holds |
| --- | --- |
| `params.py` | every constant with its source, and the options above |
| `model.py` | the network, compiled with numba, the pulse trains and how far they reach |
| `controlled.py` | `OlumuyiwaPlant`, the shared `Plant` interface |
| `analysis.py` | firing rate, spectrum and order parameter |

[`adapters/olumuyiwa2025_panels.py`](../../../adapters/olumuyiwa2025_panels.py) runs the comparisons. Tests: `test_olumuyiwa2025.py` here and
`tests/test_olumuyiwa2025_controller.py`. They check the code, not the paper's results.
