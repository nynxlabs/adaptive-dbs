# plants/parkinsons/shi2021

> **in progress. a difference here may well be ours, not the paper's.**

Single spiking cells: 10 each in the STN, GPe and GPi, with a rhythmic input from the cortex to the STN and a steady one from the striatum to the
GPe. The paper asks how these two inputs make the cells fire together, and how they strengthen slow rhythms of 2 to 10 Hz, the range of tremor.
From Shi, Du & Wang (2021), "Interaction of Indirect and Hyperdirect Pathways on Synchrony and Tremor-Related Oscillation in the Basal Ganglia"
(Neural Plasticity 2021:6640105, [doi](https://doi.org/10.1155/2021/6640105), CC BY 4.0).

**State: being checked.** The network runs, and its first check passes. We've paused the paper's two main experiments, because our GPe falls silent at one
end of the first one ([below](#scores-so-far)). Everything here is written from the papers named on this page, and this is how far we got. We haven't
looked for or opened any code for it.

For its cells, the paper sends its readers to So, Kent & Grill (2012), so this network uses the cells of [our build of that paper](../so2012/README.md).
Our GPe and GPi cells there fire much too fast, and we're still looking for why. This network inherits that.

## Scores so far

We wrote the check and a stop rule down before the runs, from statements in the paper's text. Each row is the mean of 50 parkinsonian networks without
cortical input, over one second. Every network has its own wiring and starting state, the same in each row.

| Striatal input to the GPe, uA/cm² | GPe, spikes/s per cell | GPe cells that fire, of 10 | GPi, spikes/s | STN, spikes/s |
| --- | --- | --- | --- | --- |
| 0 | 94 | 5.4 | 302 | 18.5 |
| -14 | 0 | 0 | 480 | 30 |
| -16 | 0 | 0 | 480 | 30 |

- **Passed, 1 of 1:** at -16 the GPe is silent in all 50 networks, as the paper says, and at 0 it fires in all 50. The pass says little: an input that
  strong would probably silence these cells whatever else we had wrong.
- **Then we stopped.** The paper follows the GPe's synchrony from 0 down to -14, and ours is already silent at -14, in all 50 networks. We had decided to
  stop if that happened in more than half. Without spikes there, 4 of the 10 checks we wrote for that experiment can't be scored.
- **Two things we tried don't change it.** How long a spike drives the STN's synapses barely moves the numbers at 0 and -16 (we didn't try it at -14). And two
  versions of a change of ours to the GPe cell, which aren't here yet, leave the GPe silent at -14 too.

**Not run yet:** synchrony and slow rhythms against the striatal input (10 checks) and against the cortical input (17 checks). Their code is in the panels file. The
paper's maps of both inputs together (Figs. 11 and 12) aren't built.

The runs are from December 26, 2026, in double precision, on seed 0. To repeat the table (about 2 minutes of processor time):

```bash
uv run python -c "
from adapters.shi2021_panels import silent
t = silent(dict(n_runs=50, run_ms=1500, extra=[-14], workers=4), seed=0)['features']
print(*zip(t['x'], t['y']), sep='\n')"
```

## Try it

```python
from adapters.interface import StimCommand
from plants.parkinsons.shi2021 import ShiPlant

plant = ShiPlant({"g_min": 0.8, "cortex_hz": 25.0}, seed=0)      # parkinsonian, with cortical input
plant.reset()
r = plant.step(1.5, StimCommand())
v = plant.voltages("gpe")[:, 5000:]                              # cells x time, first 500 ms dropped
```

| Config | Default | Meaning |
| --- | --- | --- |
| `state` | `"parkinsonian"` | or `"healthy"`: only the bias currents differ |
| `i_str_gpe` | 0 | striatal input to the GPe, uA/cm², 0 to -14 in the paper |
| `g_min`, `cortex_hz` | none | strength (mS/cm²) and frequency (5, 25 or 60 Hz in the paper) of the cortical input; none turns it off |
| `u_reading` | `"while_above"` | how long a spike drives the STN's synapses, see below |
| `step_ms` | 100 | control step |

It reports each group's firing rate every step, and its mean voltage every 0.1 ms. Single cells come from `voltages()` and `spike_times()`.

**It takes no stimulation.** We found none in the paper and haven't added any, so you can't run a controller on it yet.

## Where the values come from

| | Ours | From |
| --- | --- | --- |
| wiring, bias currents, both inputs, the STN's synapse (Eq. 5) | as in this paper | the paper |
| the cells, the strengths and reversal potentials of the synapses, the GPe's synapse (Eq. 6) | So, Kent & Grill (2012), Tables 2 to 4 and 6 | the paper this one points to |
| how long a spike drives the STN's synapses, `u(t)` in Eq. 5 | as long as the sending cell stays above -10 mV. `u_reading` also takes `"one_step"` (one 0.01 ms step) and `"jump"` (z jumps by 0.0234) | similar work: [Ji & Lao (2026)](https://doi.org/10.3934/era.2026110), Eq. 2.5, for the same kind of synapse. A best guess, not this paper's value |
| runs per point, and the time we score | 50 runs of 1,500 ms, without the first 500 | similar work: 50 runs, and rates over 1,000 ms, from [Shi & Zhang (2021)](https://doi.org/10.3934/era.2021048) |
| starting state | voltages at random from -70 to -50 mV, gates at steady state, synapses closed; new wiring for every run | our choice |
| what counts as a spike | crossing -10 mV upwards | our choice |
| the signal for the slow rhythms | the group's mean voltage, every 0.1 ms, with its mean taken out | our choice |
| the total power in the peak tremor power (Eq. 12) | all frequencies | our choice |

All synaptic currents are subtracted, so the STN excites and the GPe inhibits. For the step in Eq. 6 we use the logistic function.

## Files

| File | Holds |
| --- | --- |
| `params.py` | the constants, and where each one comes from |
| `parts.py` | wiring, synapses and inputs in plain numpy, written from this paper alone |
| `model.py` | the network and its integrator, compiled with numba |
| `controlled.py` | `ShiPlant`, the shared `Plant` interface, without stimulation |

[`adapters/synchrony.py`](../../../adapters/synchrony.py) has the paper's four measures: voltage and spike synchrony, the share of power at 2 to 10 Hz, and the peak
there. They work on any circuit that records single cells. [`adapters/shi2021_panels.py`](../../../adapters/shi2021_panels.py) runs the comparisons. Tests: the three
files here and `tests/test_synchrony.py`. They check the code (the network against a second one put together from `parts.py` and So et al.'s equations, and the
measures on known signals), not the paper's results.
