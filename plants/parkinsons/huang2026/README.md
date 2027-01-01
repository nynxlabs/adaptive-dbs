# Huang et al. 2026: parts of a cortex, basal ganglia and thalamus network

> **in progress. a difference here may well be ours, not the paper's.**

**Status: built, parts only. This isn't a circuit you can run, and nothing has been compared with the paper.** The single cells and a few
other pieces are here. The network that joins them isn't.

The paper (Huang, Chen, Lai, Cho, Sung, Chang & Lin 2026, Front Comput Neurosci 20:1950516, doi
[10.3389/fncom.2026.1950516](https://doi.org/10.3389/fncom.2026.1950516), CC BY 4.0) has 200 Hodgkin-Huxley cells of 11 types, in the cortex,
thalamus, striatum, GPe, GPi and subthalamic nucleus (STN), with 130 Hz stimulation of the STN. We wrote these parts from the paper and its
supplement only, and haven't looked for or opened any code for it.

## What's here

- `cells.py`: the equations of all 11 cell types (Table S1), each cell on its own
- `parts.py`: synaptic gates, applied current, stimulation pulses, and spike and band readouts
- `params.py`: cell counts, connections (Table 1), Parkinson's changes (Table 2), stimulation settings

Two choices of ours: we take all 36 connections from Table 1, and voltages are in mV everywhere, also inside the striatal cells' calcium current.

```bash
uv run pytest -q plants/parkinsons/huang2026
```

The tests check the code against a second copy of the equations, typed out separately, and against cases worked by hand. They say nothing
about how the cells or the network behave.

## What you can use it for now

- **Try one cell.** Each function gives the cell's rate of change, so you can step it forward with your own solver and your own input current.
- **Start your own network** from the cell counts, connections and synaptic gates. You'd have to choose what's in the table below.

This puts one STN cell at -60 mV, with its gates at rest there, and asks how fast its voltage changes (mV per ms):

```python
from plants.parkinsons.huang2026 import cells, params

y = cells.settled("STN", -60.0)
healthy, parkinsons = params.I_APP_MEAN["STN"]
print(cells.stn(y, i_app=healthy, i_dbs=0.0, i_syn=0.0)[0])
```

It has no `Plant` interface, so no controller can run on it.

## What's missing

Going off the paper and its supplement, this is how far we got. We haven't found these yet, so we haven't built the network:

| We haven't found | What we do for now |
| --- | --- |
| how a synapse's gate becomes a current: the formula, the reversal potentials, and how Table 1's conductances scale it | `i_syn` is a required argument |
| the random background input to the cortical pyramidal cells: its rate, size and shape | `i_poisson` is a required argument |
| how pulses from the cortex and thalamus are shifted and stacked before they reach the striatum | not built |
| which cell connects to which, gap junctions included | not built; `gap_current` takes the pairs |
| which of the three severities the Parkinson's runs use | `striatal_input` is a required argument, kept within Table 2's range |
| the visual input's level between its pulses | no pulse generator |
| what `r_dt` stands for in the STN and GPi synapses | our choice: one over the time step, so a single spike's peak equals `k` |
| whether the applied current is drawn once per cell or at every step | one draw per call |
| the start values | yours to choose; `settled` gives the gates at rest at a voltage you pick |
| which stimulation phase comes first, and any gap between the two | required arguments |
| how the spectrum behind each band power is made | `band_power` takes a spectrum |

The paper also has sleep and propofol states. Only propofol's slower decay of the synaptic gates is here (`anesthesia`).
