# Ortone et al. 2023: two beta loops in the basal ganglia

**in progress. a difference here may well be ours, not the paper's.**

A spiking network of 13,872 cells: two kinds of striatal output cell (D1 and D2), fast-spiking cells (FSN), two kinds of GPe cell
(GPe-TI and GPe-TA) and the STN. It has two loops that each make a beta rhythm, one through the striatum and one through the STN, and the
paper asks what happens to them as dopamine is lost, which drives the D2 cells harder.

Our implementation, written from Ortone, Vergani, Ahmadipour, Mannella & Mazzoni (2023), "Dopamine depletion leads to pathological
synchronization of distinct basal ganglia loops in the beta band", *PLoS Comput Biol* 19(4):e1010645 (CC BY 4.0), and its S1 Text. We
haven't opened its authors' code.

**Status: being checked.** Going off the paper, 9 of 12 checks on the firing rates hold on every seed ([scores](#how-far-we-got)).
**We haven't looked at beta yet**, so nothing here says whether our network makes the paper's rhythms.

## What's here

- `params.py`: constants with their sources, and `Readings`, the choices we had to make
- `model.py`: `full_model(dopamine, n)`, `two_loop_model(helper_rates_khz, eps, ...)`, `Network`, `simulate` (0.1 ms Runge-Kutta, numba)
- `analysis.py`: the paper's measures: spectrum, mean frequency, beta intensity without its bias
- `controlled.py`: `OrtonePlant`, the shared `Plant` interface, in 1 ms steps
- [`adapters/ortone2023_panels.py`](../../../adapters/ortone2023_panels.py): the paper's protocols

```python
from plants.parkinsons.ortone2023 import Network, full_model, simulate

record = simulate(Network(full_model(dopamine=1.0), seed=0), keep_ms=1000)
{name: round(record.rate(name), 1) for name in record.sizes}   # mean firing rates, Hz
```

One simulated second takes about 7 s on one CPU thread of a busy machine, and 66 s for the paper's largest network (`n=8`, 0.9 GB).
Tests: `uv run pytest -q plants/parkinsons/ortone2023 tests/test_ortone2023_panels.py`.

**The stimulation is our addition; the paper has none.** A pulse adds the same rectangular current (pA) to every STN cell. Nothing links it
to electrodes, axons or milliamps, so its ranges have no default, and a result with it says nothing about the paper.

## How far we got

The checks come from the paper's text and captions, none from a value read off a plot. We wrote them, their margins and the seeds down
before the first run. A check counts only if it holds on all four seeds (0 to 3). Each seed draws its own networks, and rates are means over
10 s after 0.5 s of warm-up, at the paper's reference size (`n=1`). `D_d` is the paper's dopamine setting: higher means more dopamine is lost.

**At D_d = 1: 5 of 6.**

| Cells | Range in the paper, Hz | Ours, Hz | |
| --- | --- | --- | --- |
| D1 | 0.5 to 2.5 | 0.51, 0.47, 0.43, 0.46 | just below on three of four seeds |
| D2 | 0.5 to 2.5 | 2.28 to 2.41 | holds |
| FSN | 10 to 20 | 18.2 to 18.8 | holds |
| GPe-TI | 40 to 60 | 54.6 to 55.7 | holds |
| GPe-TA | 5 to 15 | 11.4 to 12.4 | holds |
| STN | 12 to 20 | 16.3 to 16.7 | holds |

**As dopamine is lost: 4 of 6.**

| Check | Ours | |
| --- | --- | --- |
| D2 fires more, by at least 0.2 Hz (our margin) | 1.3 to 1.5 Hz more | holds |
| D1 fires less | 1.0 to 1.2 Hz less | holds |
| D1 in 0.5 to 2.5 Hz at D_d = 0.9 | 1.11 to 1.34 | holds |
| D2 in 0.5 to 2.5 Hz at D_d = 0.9 | 1.49 to 1.69 | holds |
| D1 in 0.5 to 2.5 Hz at D_d = 1.1 | 0.11 to 0.13 | below on all four |
| D2 in 0.5 to 2.5 Hz at D_d = 1.1 | 2.98 to 3.07 | above on all four |

- **The two at D_d = 1.1 may come from our choice of end.** We found 0.9 to 1.1 given for the paper's two-loop version, not for the full
  network, and used it for both. The same goes for the two at 0.9: for the full network the paper calls 0.90 an intermediate value, so
  its low end may be lower than ours. We'll settle that before any beta run.
- **Why we stopped before beta.** Our rule, written before the runs, was to look at beta only if all six rates at D_d = 1 held on every seed.
  D1 is a near miss, and we count it as a miss.
- **Still looking for why D1 is low.** We wrote the network a second time from the paper's text, separately from this code. Over 32
  other seeds, in shorter runs of 2 s, D1 fires at 0.48 Hz in both, so a slip in our code is less likely. Both share the choices below, so one of those could still be it.

We also ran three other choices, on seeds 10 to 13. They show what a choice is worth and don't replace the score. With each of them, at
least one of the six rates is outside its range on every seed.

| Instead of our choice | D1 at D_d = 1, Hz | D2 at D_d = 1, Hz |
| --- | --- | --- |
| a narrower spread of the outside weight (`ext_spread="full"`) | 0.39 to 0.43 | 2.19 to 2.32 |
| scattered starting voltages (`initial="spread"`) | 0.44 to 0.48 | 2.25 to 2.38 |
| the FSN's cubic term above V_b (`fsn_w="above"`) | 0.75 to 0.79 | 3.12 to 3.22 |

## What we couldn't find in the paper, and what we chose

| Not found | Ours |
| --- | --- |
| starting state | every cell at E_L, no adaptation or conductance (`initial="spread"` is the other) |
| whether the 0.05 nS spread of the outside weight is a half or a whole width | half: w ± 0.05 (`ext_spread="full"`: w ± 0.025) |
| self-connections, double connections | none; every other pair is linked by its own coin flip |
| order inside a step | inputs, Runge-Kutta step, spikes and resets; a spike arrives one delay after the end of its step |
| what happens when the exponential overflows on a spike's upstroke | V counts as at most V_peak inside the Runge-Kutta stages |
| whether the 4 repeats share a network | each draws its own |
| lowest and highest dopamine setting for the full network | 0.9 and 1.1, as for the two-loop version |
| the FSN's target range | 10 to 20 Hz, our reading |
| outside rates of the two-loop version's helper populations | no default: `two_loop_model` asks for them ([what we tried](#what-came-from-similar-work)) |
| weight of the D2* helper's synapses | the changed 0.68 nS, like D2's |
| whether GPe-TA is in the two-loop version | left out, as in the paper's diagram |

The FSN's adaptation follows the paper: its cubic term acts below V_b. `fsn_w="above"` is an option of ours.

## What came from similar work

After the paper alone, we looked in related papers for what we hadn't found.

**No setting of the full network came from similar work, so its scores above are from the paper and our own choices alone.** What we read:

| Setting | What we found | Changed? |
| --- | --- | --- |
| wiring by coin flip | a later paper by the same group on the same network also describes fixed connection probabilities (Ahmadipour et al. 2026) | no |
| connection probabilities | they equal the input counts of an earlier model over this paper's population sizes (Lindahl & Hellgren Kotaleski 2016) | no |
| FSN's cubic term below V_b | both papers write it the same way | no |
| starting state, order inside a step, width of the weight's spread, self-connections and double connections | nothing that settles them | no |

**One set of values is labelled similar work: the outside rates of the two-loop version's three helpers.** This version replaces missing input
with helper populations (D2\*, GPTI\*, STN\*), each meant to fire at the mean rate of the cells it stands in for. We didn't find their outside
rates, so we tried those of the original cells in Table 2: 1.083, 1.53 and 0.5 kHz. That is our guess from the paper itself, made at this
later step. The paper says the helpers' outside rates are their own, so it may well have used others. The rates are not a default in the code.

We wrote down first that each helper should fire within 10% (our margin) of the cells it replaces, on all four seeds (200 to 203). **3 of 4
hold.** This is scored apart from the 9 of 12. Settings: the loops uncoupled (`eps=0`), D_d = 1, `n=1`, one run of 10 s per seed after 0.5 s
of warm-up, and our choices above.

| Helper / the cells it stands in for | Ours | |
| --- | --- | --- |
| D2\* / D2 | 0.90 to 0.96 | holds |
| STN\* / STN | 0.92 to 0.95 | holds |
| GPTI\* / GPTI-A | 1.02 to 1.06 | holds |
| GPTI\* / GPTI-B | 1.15 to 1.20 | above on all four |

So we stopped there and didn't run the two-loop version's rhythms. The guess may be off, or one of our other choices may be.

Read for this step, both CC BY 4.0: Ahmadipour et al. 2026, [doi:10.1371/journal.pcbi.1013280](https://doi.org/10.1371/journal.pcbi.1013280);
Lindahl & Hellgren Kotaleski 2016, [doi:10.1523/ENEURO.0156-16.2016](https://doi.org/10.1523/ENEURO.0156-16.2016).

## Not built yet

- the test of which connections matter (Fig. 3A): we didn't find the currents of its helper populations
- dopamine's effect on the wiring, and the parameter jitter (S1 Text, sections 5 and 6)
- the skewness of the momentary beta intensity: we didn't find its window

## You could help by

- telling us where one of the settings above is given, if we missed it
- checking the lowest and highest dopamine setting on the axis of Fig. 9B
- running it and comparing your firing rates with ours
