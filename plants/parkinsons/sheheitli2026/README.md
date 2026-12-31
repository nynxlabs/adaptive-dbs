# Sheheitli et al. 2026: synchronized bursting in the subthalamic nucleus

in progress. a difference here may well be ours, not the paper's.

**Status: being checked.** The first three sets of runs are scored [below](#where-it-stands). The coarse map, the hysteresis
sweep and the STN-GPe loop are written and tested on tiny networks, but haven't been run at full size.

Izhikevich cells in two versions: 5,000 STN cells that excite each other, or a loop of 5,000 STN and 2,000 GPe cells with
delays and no STN-to-STN synapses. The paper reports that with enough coupling the bursts line up, and that the LFP stand-in then
shows a beta rhythm that carries 200 to 400 Hz activity (HFO). We wrote this from the paper only (PLOS Comput Biol 22(10):
[e1014921](https://doi.org/10.1371/journal.pcbi.1014921), CC BY 4.0), and haven't opened its authors' code.

- `params.py`: constants with their sources
- `model.py`: `Wiring` (the one random network of a study) and `Network` (0.05 ms steps, numba)
- `analysis.py`: the paper's measures: spectrum, both peaks, coupling index with its shuffle test, bursts, synchrony
- `controlled.py`: `SheheitliPlant`, the shared `Plant` interface, in 1 ms steps
- `adapters/sheheitli2026_panels.py`: the figures' protocols

One simulated second takes about 0.4 to 0.8 s (STN) or 0.7 to 1 s (loop) on one CPU thread, depending on how busy the machine
is. We also tried a GPU version and dropped it: on the loop it reached about half the speed of 16 CPU processes.

```bash
uv run pytest -q plants/parkinsons/sheheitli2026 tests/test_sheheitli2026_panels.py
```

**The stimulation is ours.** The paper has none. A pulse adds the same rectangular current, in the model's own units, to
every STN cell. Nothing links it to milliamps, electrodes or axons, so its ranges have no default, and no result with it
speaks for the paper.

## Where it stands

Before running anything, we wrote down what counts as a match, from numbers and statements printed in the paper's text, table
and captions. None comes from reading a plot. How close is close enough was mostly our choice: 10% for the mean rates, 2 Hz for the slow
peaks, a factor of two for the coupling index. A check passes only if it passes on all five of our random networks (seeds 0
to 4). The runs are from dec 31 2026, in double precision.

| Runs | From | Checks passed |
| --- | --- | --- |
| the two operating points (the main one) | Figs. 8, 9 | 14 of 15 |
| from weak to strong coupling, at three excitabilities | Figs. 2 to 4 | 14 of 14 |
| isolated cells, and how many burst without coupling | Figs. 1, 5, S10 | 10 of 12 |

| | Paper | Ours, lowest to highest of five networks |
| --- | --- | --- |
| Mean rate, asynchronous / synchronous | about 44 / 40 Hz | 45.3 to 45.8 / 42.0 to 42.6 Hz |
| LFP slow peak, asynchronous / synchronous | 14 / 18 Hz | 13.7 to 14.1 / 18.1 Hz |
| Peak between bursts, asynchronous / synchronous | 16 / 20 Hz | 15 to 16 / 20 Hz |
| HFO centre, asynchronous / synchronous | 300 to 400 / 200 to 300 Hz | 330 to 342 / 196 to 217 Hz |
| Coupling index, synchronous | 0.033 | 0.020 to 0.027 |
| Cells that burst without coupling, at -64 / -58 / -53 mV | 0 / 37 / 96% | 0.1 to 0.2 / 35.8 to 36.3 / 95.0 to 95.6% |

The three checks we miss so far:

- **HFO centre, synchronous:** 196 Hz on one network, where the range starts at 200. This measure is sensitive in our hands: on another
  network, reading the smoothing kernel's 30 Hz as its width instead of its standard deviation moves it from 207 to 311 Hz.
- **Rate within bursts, isolated cell at -52 mV:** 421 Hz, where the range ends at 400. The cell's bursts have two intervals, 2.40 and 3.10 ms,
  equally often, and our measure takes the shorter. The other one is about 320 Hz.
- **Isolated cell at -58 mV:** ours doesn't count as bursting. It fires pairs about 14.5 ms apart, and the burst rule asks for under 10 ms.
  Ours start bursting at -57.5 mV. We didn't find the input this cell gets in the paper, so we chose one.

We're still looking into one more thing: on three of the five networks, one or two of the 12 synchronous repeats have no HFO peak of their
own. Our reading of the peak detector may be too strict.

**These scores replace an earlier run with two mistakes of ours.** The first run, on dec 26 2026, scored 13 of 15, 14 of 14 and 10 of 12. In
one of the 12 repeats of each point, and in all the runs without coupling, the starting voltages came from the same random numbers as the
cells' reset potentials. And repeats without an HFO peak, which have no coupling index, were averaged in as 0. We fixed both and ran everything
once more on the same five networks, with the same checks and limits. We knew the first scores by then. The check that changed is the
synchronous coupling index: its lowest network went from 0.014 to 0.020, above our lower limit of 0.0165.

We also tried our other choices (the table below), on networks 0 and 1 for the operating points, and kept the first ones whatever came
out. With `exact` decay, or the other filter order (2), all 15 checks pass on those two networks, as they do with our first choices. With the
other kernel width, the HFO centre misses on one. With an input of 8, the isolated cells miss two checks: bursting at -58 mV, and the rate between bursts.

To repeat the operating points for one network (24 runs of 23 simulated seconds; `SCRUFF_WIDTH` sets the threads):

```bash
SCRUFF_WIDTH=4 uv run python -c "
from adapters import sheheitli2026_panels as s
config = dict(decay='euler', floor_kernel='sigma', filter_order=4, cell_current=13.0, replications=12, run_s=23, keep_s=20)
t = s.regimes(config, seed=0)['features']
print(*zip(t['x'], t['y']), sep='\n')"
```

`transitions` and `cells` take the same settings.

## What we couldn't find in the paper, and what we chose

| Open | What we do |
| --- | --- |
| The random seed of its one network | `Wiring(network_seed)`; we use several |
| Order of updates within a step | voltage (two half steps), recovery with the new voltage, decay, resets, arriving spikes |
| Decay of synapses over a step | Euler, like the rest (`exact` is the other) |
| Self-connections | none |
| Constant input to the isolated cells | 13: the network's 8 plus the median offset of 5 (8 alone is the other) |
| Spread of the GPe's background current | the same cut-off quantiles as the STN's |
| Loop LFP stand-in, "total membrane current" | the whole right-hand side of the STN voltage equation, after each step |
| "30 Hz Gaussian kernel" in the HFO detector | its standard deviation (`fwhm` is the other) |
| Band-pass filter for the coupling index | Butterworth, order 4, forwards and backwards |
| Phase bands when no slow peak is found | centres 8 to 35 Hz, 1 Hz apart, largest index kept |
| How the between-burst peak was read | intervals above 30 ms, as frequencies, 1 Hz bins |

Not built: the GPe burst classifier (S13 Fig), the Gaussian spread and sparser wiring controls (S6, S7 Fig), the loop with
15,000 GPe cells (S14 Fig), and the finer passes of the hysteresis sweep.
