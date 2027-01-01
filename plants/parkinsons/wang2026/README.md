# plants/parkinsons/wang2026

> **in progress. a difference here may well be ours, not the paper's.**

**Where it stands: parts only.** We've built [some of the pieces](#whats-here), and their tests pass. There's no whole network yet, so
nothing can be compared with the paper and there are no scores.

The paper is Wang, Xu, Liu et al. (2026), "Dynamical Analysis of Abnormal Oscillatory Activity in the BG and PPN Associated with
Sleep-Related Alterations in Parkinson's Disease and Its Modulation by DBS" (Brain Sciences 16(11):1173,
[doi](https://doi.org/10.3390/brainsci16111173), CC BY 4.0). Its network has nine groups of 10 spiking cells: two in the cortex
(rCTX, iCTX), two in the striatum (D1, D2), the STN, GPe, GPi, thalamus, and the PPN (pedunculopontine nucleus, a brainstem area
involved in movement and sleep). It compares slow delta (1 to 4 Hz) and beta (13 to 30 Hz) activity in healthy and parkinsonian
networks, then stimulates the STN, GPi or PPN at 0 to 130 Hz.

We wrote these parts from the paper alone, and haven't opened its authors' code.

## What's here

| File | Holds |
| --- | --- |
| `params.py` | the constants we use, each with its section, equation or table, and the band powers of Tables 6 and 7 |
| `parts.py` | the random wiring, the healthy and parkinsonian connection strengths, the two synapse waveforms, the cortical cells, starting voltages, and the DBS pulses |
| `measures.py` | the synchronization index, firing rate, spectrum of spike trains, band power, and distance from the healthy state over a frequency sweep |
| `test_wang2026.py` | tests on small made-up cases |

## What you can use now

- **The measures** work on any circuit that records single cells: give them spike times or voltages.
- **The cortical cells, synapse waveforms, wiring and pulse train** run on their own, as building blocks for a network of yours.

```python
import numpy as np
from plants.parkinsons.wang2026.measures import band_power, spike_psd

spikes = [np.arange(200.0, 2000.0, 50.0)] * 10      # ten cells firing at 20 Hz, times in ms
f, p = spike_psd(spikes, 200.0, 2000.0, bin_ms=1.0, pooled=False, remove_mean=True)
print(band_power(f, p, "beta"), band_power(f, p, "delta"))
```

There's no `Plant` interface, so no controller runs here.

## What's missing

Seven of the nine cell groups, all but the cortex, aren't built, and neither is the network. This is what we haven't found in the paper yet:

| We haven't found | So we haven't built |
| --- | --- |
| the gating functions and time constants of the ionic currents (the paper's cell models come from earlier papers, which this version doesn't use) | the cells of the STN, GPe, GPi, striatum, thalamus and PPN |
| the calcium equations | the currents in the STN, GPe and GPi that depend on calcium |
| the reversal potentials of the calcium, hyperpolarization-activated and striatal GABA currents | those currents |
| the reversal potentials of the synapses | the synaptic currents (`e_rev` is a required argument) |
| how the STN-GPe and cortex-STN strengths divide between AMPA and NMDA | those two synapses; both time courses are in `params.py` |
| which waveform the cortex-D1, D1-D1 and D2-D2 synapses use | those three synapses |
| how a synapse adds up several spikes | trains of spikes; the waveforms are for one spike |
| the starting values of the gates, calcium and cortical cells | the start of a run |
| how the spectra behind coherence are averaged | the coherence measure |

For the spectrum, we haven't found the bin width, whether the cells are pooled, or whether the mean is removed. Those are required
arguments of `spike_psd`. Whether a cell can connect to itself is one too, in `random_wiring`.

## What we chose

- **Double-exponential synapse (Eq. 9), our change:** it follows the time since the spike, and the peak time is used only to scale its
  peak to 1.
- **Connection strength (Eqs. 7 to 9), our change:** it's applied once, in the synaptic current.
- **Strengths that differ between the two states** (cortex to striatum, and GPe to GPe) come from Table 5.
- **DBS pulse (Eq. 10):** in each period, it ends at the middle.
- **Cortical cells** are reset in the same step that takes them to 30 mV.

## You could help by

- telling us the section, if the paper does say one of the things in the table above. It's free to read;
- comparing `params.py` with the paper's Tables 1 to 5. It's a list of numbers, and you don't need to code.

## Tests

```bash
uv run pytest -q plants/parkinsons/wang2026
```
