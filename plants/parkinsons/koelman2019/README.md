# Koelman & Lowery 2019: a phase-locking measure, and parts of an STN-GPe network

> **in progress. a difference here may well be ours, not the paper's.**

**Status: built, parts only.** Its phase-locking measure works now, on any circuit that records single cells. Some parts of its network are here too,
but not its cells, so there's no circuit to run. Nothing has been compared with the paper yet, so there are no scores to show.

The paper (Koelman & Lowery 2019, Front Comput Neurosci 13:77, [doi](https://doi.org/10.3389/fncom.2019.00077), CC BY 4.0) asks whether the STN
and GPe make their own beta rhythm in Parkinson's, or pick up one from the cortex and striatum. It has no stimulation and no controller. We wrote
this from the paper alone.

## The phase-locking measure

It tells you how closely cells fire in step with a rhythm. Each cell gets a number from 0 (its spikes fall anywhere in the cycle) to 1 (always at the
same point), and an angle that says which point. The whole population gets the same two.

You need each cell's spike times in ms, and a signal that carries the rhythm: the cells' voltages, or one signal such as an LFP. Here is a made-up
example: 20 cells in a 20 Hz rhythm, each firing a little after the peak.

```python
import numpy as np
from adapters import phase_locking as pl

dt = 0.5                                                   # ms between samples
t = np.arange(0, 6000, dt)
rng = np.random.default_rng(0)
v = np.cos(2 * np.pi * 20 * t / 1000) + rng.normal(0, 1, (20, len(t)))           # cells x samples
spikes = [np.arange(1000, 5000, 50) + 5 + rng.normal(0, 5, 80) for _ in range(20)]  # ms, one array per cell

f, power = pl.population_psd(v, dt)
beta = pl.peak_frequency(f, power)                         # the strongest rhythm in 13-30 Hz
phase = pl.instantaneous_phase(v, dt, beta)
cells = pl.cell_vectors(spikes, phase, dt)                 # one complex number per cell
everyone = pl.population_vector(spikes, phase, dt, over="cells")
print(beta, abs(everyone), np.degrees(np.angle(everyone)))  # rhythm in Hz, locking, angle
```

Leave out the first and last few cycles of a recording, where the filter isn't reliable. A cell with only a few spikes can look locked by chance, so check the spike
counts before you compare.

[`adapters/phase_locking.py`](../../../adapters/phase_locking.py) also has the paper's other measures: the power in a 5 Hz band, and bursts (how
often, how fast inside them, and how irregular the firing is). It needs the `signal` extra (scipy).

Two things aren't here: the balance of excitation and inhibition, which needs recorded synaptic currents, and the waveform the paper uses to turn
the cortex's and striatum's spikes into a voltage, which we didn't find. If you only have spikes, bring your own signal for the rhythm.

What we chose, where we didn't find a setting:

| Open | Ours |
| --- | --- |
| whether the population's number averages cells or spikes | you choose, with `over` |
| what "4th order" means for the filter | SciPy's N = 4 |
| the mean of each segment in the spectrum | removed, SciPy's default |
| the firing rate inside a burst | intervals over time, averaged over a cell's bursts |

## The parts of the network

The paper's network has 50 STN and 100 GPe cells, each made of many compartments, driven by 1,000 cortical and 2,000 striatal spike generators.

| File | Holds |
| --- | --- |
| `params.py` | the constants of the wiring, synapses and inputs, each with its table or section |
| `parts.py` | random wiring; nine synapses that weaken or strengthen with use, solved exactly between spikes; how they change in the parkinsonian state; random and bursting inputs |

You can use them to build a network of your own, or to look at one synapse. They don't fire by themselves.

**What's missing:** both cells, and with them the network. The paper takes its cells from two published models: the STN cell from Gillies & Willshaw,
and the GPe cell from Günay et al. 2008. We haven't built either. For a whole network we'd also need some settings we haven't found in the paper:

- the unit of the synapses' strengths, and where on the branches each one sits within its range
- how strong the cortical synapses are in the parkinsonian state (the paper takes this from Shen & Johnson 2005, which we haven't read)
- how many spikes a cortical burst has
- the unit of the noise in each cell
- the number of runs and seeds

Our choices in the parts:

- **Which state the synapse tables describe:** we didn't find it, so `synapse()` asks (`table_state`).
- **Order at a spike:** the release probability jumps first, and its new value sets the release.
- **Burst inputs:** `add_bursts()` asks how many spikes, how wide a gap to clear around each burst, and how much the start times vary. The spikes inside a burst aren't shifted on their own.
- **Delay from GPe to STN:** 2 ms, from Table 3.
- **Striatal synapses:** within 200 µm of the cell body, from Table 5.
- **The slow (GABA_B) synapses between GPe cells:** we didn't find how they change with use, so `synapse_response()` asks you to fill that in.
- **Wiring:** the extra random spike generators count as possible sources, a cell's sources are all different, and no GPe cell inhibits itself.

```bash
uv run pytest -q plants/parkinsons/koelman2019 tests/test_phase_locking.py
```

The tests check our code, not the paper's results. The values they use for settings we didn't find are made up.

## You could help by

- trying the phase-locking measure on your own circuit or recordings, and telling us where it gets in your way
- telling us where one of the settings above is given, if we missed it
- building one of the two cells from its own paper (check its row in [LICENSES.md](../../../LICENSES.md) first)
