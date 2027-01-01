# Hahn & McIntyre 2010: parts of an STN, GPe and GPi network under DBS

> **in progress. a difference here may well be ours, not the paper's.**

**Status: parts only, nothing compared.** This isn't a circuit you can run or stimulate yet. Its tests check our code against values worked
out by hand, not against the paper's results. There are no scores to show.

The paper (*Modeling shifts in the rate and pattern of subthalamopallidal network activity during deep brain stimulation*, J Comput
Neurosci [28:425](https://doi.org/10.1007/s10827-010-0225-8)) fits a network of 500 cells to recordings from parkinsonian monkeys, then
asks how DBS or a lesion of the STN changes the bursts of the GPi. The STN, GPe and GPi are parts of the basal ganglia. We wrote these
parts from the [author manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC2881193/) only, for facts only and in our own words, and
haven't opened any code for it.

## What's here

| File | Part | From |
| --- | --- | --- |
| `params.py` | the constants, with where each is given | § 2, Tables 1 and 5-7, Appendix |
| `parts.py` | the STN cell and the pallidal (GPe and GPi) cell: gates, currents, calcium and voltage | § 2.1, Appendix |
| `parts.py` | one synapse, from the times its spikes arrive | § 2.1, Appendix |
| `parts.py` | the two pathways that stay inside a channel: STN to GPe, and GPe to GPi | § 2.1 |
| `parts.py` | spike trains from the cortex and striatum that follow a 16 Hz rhythm | § 2.2 |
| `parts.py` | DBS pulses that set off part of the STN's output, and the block of cells to stimulate or remove | § 2.4 |

Where we didn't find a value, it's an argument you have to give: `CellSettings`, `InputIntervals`, and a synapse's `alpha` and `beta`.

## What you can use it for now

- beta-like input for a spiking model of your own: spike trains that follow a shared 16 Hz rhythm
- DBS that reaches only part of the STN, and doesn't set off every cell at every pulse
- the cells and the synapse in a model of your own, once you pick the missing constants
- a starting point for building the rest

```python
import numpy as np
from plants.parkinsons.hahn2010 import InputIntervals, params, parts

rng = np.random.default_rng(0)
mine = InputIntervals(background_sd=10.0, active_mean=8.0, active_sd=2.0)  # our made-up numbers, not the paper's
spikes = parts.input_train(rng, 1000.0, p_active=params.P_ACTIVE["mptp"],
                           background_mean=params.BACKGROUND_MS["ctx_stn"]["mptp"], intervals=mine)
pulses, cells = parts.dbs_events(rng, 1000.0)
print(f"{spikes.size} input spikes, {pulses.size} STN outputs set off by DBS, in one second")
```

```bash
uv run pytest -q plants/parkinsons/hahn2010
```

## What's missing

Not built yet:

- the network, and the shared `Plant` interface
- the fit that sets its strengths
- what DBS does inside a stimulated STN cell: a small current, and pulses that cancel the cell's own spikes
- the burst detector, and the paper's other measures

What we couldn't find in the paper:

| For | Still looking for |
| --- | --- |
| the cells | reversal potentials, membrane capacitance and membrane area |
| the synapses | how fast they rise and decay (`alpha`, `beta`) |
| the inputs | the interval between spikes in an active phase, and how much the background interval varies |
| the wiring | which neighbouring channels STN to GPi, GPe to STN and GPe to GPe reach. Fig. 1 draws the wiring, and we haven't read it yet |
| the strengths | each of the 25 fitted networks. We have their means (Table 1), and haven't settled whether those already include the parkinsonian dopamine factor |
| DBS | the size and length of the current in a stimulated cell, and how close in time a pulse and a spike cancel |
| running it | the time step, integration method, starting state, and the voltage that counts as a spike |

## Our choices

- Each gate's time constant uses the paper's equation, with every part of it in ms.
- Calcium uses the paper's numbers with no extra unit factor.
- When an input turns active or quiet, its next interval is drawn afresh. So the first spike of an active phase comes one interval after the
  phase starts. Intervals of zero or less are drawn again.
- The first beat of the 16 Hz rhythm is at time 0.
- Whether a pulse sets off a cell is drawn for each cell and each pulse.
- Cells of one channel are numbered together.

## You could help by

- telling us where one of these values is given, if we missed it
- reading the wiring off Fig. 1
- building one of the missing parts
