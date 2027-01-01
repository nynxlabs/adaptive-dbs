# Corbit et al. 2016: parts of a loop between the GPe and the striatum

> **in progress. a difference here may well be ours, not the paper's.**

**Status: parts only, nothing compared.** This isn't a circuit you can run or stimulate yet, because it has no cells. The tests check our
code against small cases worked out by hand, not against the paper's results. There are no scores to show.

The paper is Corbit, Whalen, Zitelli, Crilly, Rubin & Gittis (2016), "Pallidostriatal Projections Promote β Oscillations in a
Dopamine-Depleted Biophysical Network Model" (J Neurosci 36:5556, [doi](https://doi.org/10.1523/JNEUROSCI.0339-16.2016)). Its model is
a loop of 56 spiking cells: 8 in the GPe (external globus pallidus), and in the striatum 8 fast-spiking interneurons (FSI) and 40 medium
spiny neurons (MSN). It asks how the connection from the GPe to the FSIs helps beta grow when dopamine is lost.

The paper is CC BY-NC-SA 4.0. We took facts from it, and the words and code here are our own. We haven't opened its authors' code or used the
papers its cells come from.

## What's here

| File | Part | From |
| --- | --- | --- |
| `params.py` | how many cells, how likely and how strong each connection is, and what changes without dopamine | Methods, Table 2 |
| `parts.py` | random connections, with the same number of inputs for every cell of a group | Methods |
| `parts.py` | the synapse's gate and current | Methods, Eq. 2 |
| `parts.py` | the input current, and an input that rises and falls at a chosen frequency, with noise | Methods, Eq. 3 |
| `measures.py` | how closely a group of cells fires together, and which spikes are synchronous | Methods, Model analysis |

## What you can use it for now

- **The two measures** work on spike times from any circuit that records single cells.
- **The connections, synapses and input** work on their own, as building blocks for a network of yours.

```python
import numpy as np
from plants.parkinsons.corbit2016.measures import spike_synchrony, synchronous_spikes

spikes = [np.arange(5.0, 2000.0, 50.0)] * 4                 # four cells in step, times in ms
print(spike_synchrony(spikes, 0.0, 2000.0))                 # 1.0
print(synchronous_spikes(spikes, count="cells")[0].mean())  # 1.0: every spike of the first cell is synchronous
```

There's no `Plant` interface, so no controller runs here.

## What's missing

| We haven't found in the paper | So for now |
| --- | --- |
| the powers of the cells' gates, and the membrane capacitances | the cells aren't built |
| the GPe cell's calcium, and some of the MSN's gates (the paper points to earlier papers for these) | the same |
| the size of each group's steady input, with and without dopamine | the same |
| the formula of the smooth step that opens a synapse | you give its value, `release` |
| the level the rhythmic input swings around | `g_min` is a required argument |
| how long one draw of the input's noise lasts | you choose when to draw |
| whether a cell can connect to itself | `allow_self` is a required argument |
| the filter behind its local field potential, and how the power is scaled | neither is built |
| how overlapping pauses of the FSIs are counted | the pause count isn't built |
| how the random inhibition that stands in for the GPe-FSI connection is drawn | it isn't built |

## What we chose

- **The synapses' `a` and `b`** are rates, in 1/ms.
- **A cell's inputs** all come from different cells.
- **Healthy and depleted networks** are drawn separately. With the same seed, the connections onto the MSNs differ.
- **Synchronous spikes** have at least three others close by. You say whether that means three spikes, a cell's own
  other spikes included, or three other cells: `count` has no default.

## You could help by

- telling us the section, if the paper does say one of the things in the table above. It's free to read;
- building one of the cells from the paper it comes from.

## Tests

```bash
uv run pytest -q plants/parkinsons/corbit2016
```
