# plants/parkinsons/leblois2006

> **in progress. a difference here may well be ours, not the paper's.**

Two motor loops that compete. Each runs through the cortex, striatum, STN, GPi and thalamus, and stands for one action. The way through the
striatum feeds a loop back on itself positively, the way through the STN negatively, and each STN also reaches the other loop's GPi. Dopamine
sets how strongly the cortex drives the striatum, and the striatum's thresholds. From Leblois, Boraud, Meissner, Bergman & Hansel (2006), "Competition between feedback loops
underlies normal and pathological dynamics in the basal ganglia" (J Neurosci 26:3567-3583,
[doi](https://doi.org/10.1523/JNEUROSCI.5050-05.2006), CC BY-NC-SA 4.0). We read it for facts only: the code and the words here are ours.

It comes in two sizes:

- **reduced:** one average activity per area and loop, without noise;
- **full:** 1,000 cells per area and loop (10,000 in all), wired at random, with noise.

**State: being checked.** This is the build from the paper alone. We haven't looked for or opened any code for it.

## Scores so far

We wrote the checks down before the first run with the paper's values, from numbers in its text and captions. None comes from reading a plot.
How close is close enough was our choice: 25% either way for the rates, for example.

| Runs | Checks passed |
| --- | --- |
| reduced model: rest, and its four regimes | 8 of 12 |
| full network at rest, normal dopamine | 3 of 9, the same three on all four seeds |
| full network as dopamine falls | not run (7 checks) |
| full network choosing between two actions | not run (10 checks) |

So the paper's main results on the full network are still to come.

**The reduced model.** One weight, from the cortex to the striatum, moves it between regimes:

| | Paper | Ours | Checks passed |
| --- | --- | --- | --- |
| first rhythm, with no delay and with 20 ms | 31.8 and 12.8 Hz | 31.83 and 12.82 Hz | 2 of 2 |
| rest: cortex, GPi, thalamus (spikes/s) | 0, 80, 20 | 6.2, 101, 32 | **0 of 3** |
| weight 0.7 | one loop's cortex active, the other silent | the same | 1 of 1 |
| | lets go of the choice once the input ends | keeps it | **0 of 1** |
| weight 0.4 | both loops even and steady | the same | 2 of 2 |
| weight 0.05 | both loops swing in step | the same, near 10 Hz | 2 of 2 |
| weight 0.9 | keeps the choice after the input ends | the same | 1 of 1 |

- **The first two passes check our algebra, not the simulation.** They're solved from the model's stability equation, and we knew they'd pass.
- **The pass at 0.9 says little,** because ours keeps the choice at 0.7 too.
- **The misses go together:** our cortex stays active without any input, and that may be why the choice at 0.7 doesn't let go. We expected
  these misses from hand calculations with our version, and we're still looking for what differs.

**The full network at rest.** Ranges over seeds 0 to 3, each with its own wiring and noise, over 10 s:

| | Paper | Ours | |
| --- | --- | --- | --- |
| cortex | 5 spikes/s | 9.1 to 9.3 | missed |
| GPi | 80 | 150 to 152 | missed |
| STN | 20 | 38.4 to 38.6 | missed |
| thalamus | 25 | 20.8 to 21.0 | passed |
| striatum | 0.6 | 11.6 to 11.8 | missed |
| striatal cells that are silent | half | none | missed |
| cortex, difference between the loops | none | 0.2 to 0.5% | passed |
| GPi, difference between the loops | none | 0.2 to 0.7% | passed |
| rhythm in the GPi | none | swings by 110 to 113% of its mean | missed |

Our full network already has a strong slow rhythm at normal dopamine. We're still looking for why. What we know about our side:

- **Four settings we varied don't decide it** (seeds 10 to 13). Each also passes 3 of 9, and the rhythm stays. With noise scaled to the time step, or 333
  striatal inputs per GPi cell instead of 48, the numbers barely change. The other two are other ways for dopamine to set the striatum's thresholds,
  and aren't in the code here. One changes little. The other brings the cortex into range (5.3 spikes/s) and the striatum down to 1.8, takes
  the thalamus out of range (17), and swings by 83 to 85%.
- **The dopamine runs start from this same state,** so we expect to miss their check on when the rhythm first appears.
- **We expect misses in the choice runs too,** from hand calculations with our version: we don't expect our full network to hold on to a choice.
- **The rates in spikes/s rest on a factor of ours,** 250 per unit of activity. The rhythm, the evenness and the silent cells hardly do.

The runs are from December 26, 2026. The reduced model ran in double precision; the full network keeps its synapses in single precision. To
repeat them for one seed (about two and a half minutes on one processor core; without the two thread
settings it can take far longer):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -c "
from adapters import leblois2006_panels as p
small = dict(onset_delays_ms=[0, 20], settle_ms=5000, keep_ms=8000, after_ms=2000,
             g_str_ctx=dict(broken=0.7, linear=0.4, oscillating=0.05, multistable=0.9))
for t in (p.reduced_regimes(small, seed=0), p.rest(dict(warmup_ms=1000, keep_ms=10000, quiet_hz=0.05), seed=0)):
    print(*zip(t['features']['x'], t['features']['y']), sep='\n')"
```

## Try it

```python
from plants.parkinsons.leblois2006 import Network, analysis, params, reduced

net = Network(reduced(g_str_ctx=0.05))          # a weak path through the striatum
net.advance(10_000, ctx=0.03)                   # 5 s to settle, in steps of 0.5 ms
gpi = net.advance(16_000, ctx=0.03).full[:, 3, 0] * params.RATE_PER_UNIT    # spikes/s, loop 1
print(analysis.rhythm(gpi, params.DT))          # its frequency (Hz) and size (spikes/s)
```

`Network(detailed(dopamine=100.0), seed=0)` is the full one, with dopamine in % of normal.

**Stimulation is our addition:** the paper has none. `LebloisPlant` gives either size the shared `Plant` interface, and needs a `DBSDrive`. It adds the
average of the pulse train to every STN cell, with a strength you choose, so a controller's result would say as much about that choice as
about the model. The paper's rhythm is near 11 Hz, so a controller that reads beta (13 to 30 Hz) doesn't suit this circuit.

## What we didn't find, and chose ourselves

| | Ours |
| --- | --- |
| gain of each area's cells | 1, which the paper's steady states imply |
| spikes/s per unit of activity | 250, from the STN's threshold and resting rate in the reduced model |
| the noise and the time step | a fresh draw with the given SD every step; `noise="density"` scales it with the step |
| time constants of the full network | the reduced model's, 5 and 20 ms |
| size of the steady input in the reduced runs | the middle of the range where every area can be active, at most the cortex's threshold |
| starting state | every synapse silent, then a warm-up |

And where we picked one way to read it:

| | Ours |
| --- | --- |
| weight of one connection | the strength G divided by the average number of connections |
| random wiring | each pair is connected or not by its own draw |

## Files

| File | Holds |
| --- | --- |
| `params.py` | every constant with its source; `reduced(g_str_ctx)`, `detailed(dopamine)`, and `Readings`, the choices you can change |
| `model.py` | `Network`, the equations of both sizes, and the movement inputs |
| `analysis.py` | the reduced model's steady states and stability, and the rhythm measure |
| `controlled.py` | `LebloisPlant`, the shared `Plant` interface |

[`adapters/leblois2006_panels.py`](../../../adapters/leblois2006_panels.py) runs the comparisons. Tests: `test_leblois2006.py` here and
`tests/test_leblois2006_panels.py`. They check the code against the paper's equations and tables, not the paper's results.
