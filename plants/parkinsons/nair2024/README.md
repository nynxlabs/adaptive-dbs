# Nair & Chakravarthy 2024: parts of a model that reaches with an arm

> **in progress. a difference here may well be ours, not the paper's.**

**Status: parts only, nothing compared.** This isn't a circuit you can run or stimulate yet. Each part is one equation or one table from
the paper, and its tests check our code against values worked out by hand, not against the paper's results. There are no scores to show.

The paper (*A Computational Model of Deep Brain Stimulation for Parkinson's Disease Tremor and Bradykinesia*, Brain Sci
14:[620](https://doi.org/10.3390/brainsci14060620), CC BY 4.0) joins the cortex and the basal ganglia in a loop that moves a two-joint arm
toward a target. Its STN and GPe are spiking cells, and it asks how DBS changes tremor and slowness. We wrote these parts from the
paper and its supplement only, and haven't opened any code for it. "S" below is the supplement.

## What's here

| File | Part | From |
| --- | --- | --- |
| `params.py` | two sets of cell constants, synapse constants, gains, external currents, peak strengths, pulse width and frequency | S Tables 1 and 4 |
| `params.py` | connection strengths and radii for each condition (`BEHAVIOUR`, `SPECTRUM`) | S Tables 2 and 3 |
| `parts.py` | the Izhikevich cell and its reset | Eq. 15-17, 28-30 |
| `parts.py` | how dopamine sets the STN-GPe strengths, radii and the GPe current | Eq. 34-36 |
| `parts.py` | connection strength by distance, within the STN or the GPe | Eq. 33, 37 |
| `parts.py` | the value of an arm position, and its change, with the limit for Parkinson's | Eq. 8, 9, 32 |
| `parts.py` | the GPi's sum, and the output of the motor cortex and thalamus layers | Eq. 2, 39, 40 |
| `parts.py` | the arm: joint angles, muscle lengths, hand position | S Eq. 1-8 |
| `parts.py` | how the DBS current spreads over the cells | Eq. 44 |
| `parts.py` | each cell's phase between spikes, and the synchrony of a group | S Eq. 21-22 |

Where we didn't find a value, it's an argument you have to give: the spike cutoff, `sigma_v`, `b` and `n` of the output, the arm's
lengths, the DBS spread and the number of cells.

## What you can use it for now

- the cells' phases and their synchrony, on spike times from any circuit. At times when a cell isn't between two spikes, the result is NaN,
  so leave out cells that are silent
- the arm's geometry, the distance-based connections or the DBS spread, in a model of your own
- a starting point for building the rest

```python
import numpy as np
from plants.parkinsons.nair2024 import parts

t = np.linspace(0.0, 30.0, 4)
spikes = [[0.0, 10.0, 20.0, 30.0, 40.0], [0.0, 10.0, 20.0, 30.0, 40.0], [-5.0, 5.0, 15.0, 25.0, 35.0]]
print(parts.synchrony([parts.spike_phase(s, t) for s in spikes]))  # two cells in step, one half a cycle off: 1/3
```

```bash
uv run pytest -q plants/parkinsons/nair2024
```

## What's missing

Not built yet:

- the synapses' gating (Eq. 18-20, 25-27), and with it the STN-GPe network
- the LFP (Eq. 31) and the STN's firing rate (Eq. 38)
- the striatum (Eq. 4-7), and the connections and dynamics of the motor cortex and thalamus layers (Eq. 3, 41, S Eq. 17-19)
- the sensory maps and their training, and the loop that moves the arm
- the shared `Plant` interface

What we couldn't find in the paper or its supplement:

| For | Still looking for |
| --- | --- |
| the STN-GPe network | the spike cutoff, integration method and step, starting state, noise, how many cells the STN and the GPe have (a diagram in the supplement labels the basal ganglia 8x8), and the formula of the NMDA voltage factor |
| the cortex, striatum and thalamus | time constants, lateral connections, gains, and the learning rates and training set |
| the arm | its lengths, the start and target positions, and the time-out |
| DBS | how wide the current spreads |
| the measures | where the LFP is recorded, and how movement time and peak velocity are read |

What we haven't chosen yet: which of the two sets of cell constants goes to the STN and which to the GPe, which strengths to use for which of
the paper's runs, and the DBS amplitude.

## You could help by

- telling us where one of these values is given, if we missed it
- building one of the missing parts
