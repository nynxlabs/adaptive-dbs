# plants/parkinsons/dovzhenok2012

> **in progress. a difference here may well be ours, not the paper's.**

A model of parkinsonian tremor, from Dovzhenok & Rubchinsky, "On the Origin of Tremor in Parkinson's Disease" (2012, PLoS ONE 7:e41598,
CC BY 4.0, [doi](https://doi.org/10.1371/journal.pone.0041598)). It has three cells: one STN neuron, one GPe neuron, and one feedback neuron
that stands for the rest of the loop through the thalamus and cortex, with a delay on each way back. The paper asks whether tremor comes
from the loop as a whole: as dopamine falls, the connections get stronger and the STN starts to burst 4 to 8 times a second.

**State: being checked.** This is the build from the paper alone. We haven't looked for or opened any code for it, and our later try with
related papers isn't here yet. It doesn't show the tremor either.

```
        STN --excites--> GPe --inhibits--> STN
        STN --inhibits--> feedback neuron --excites, after tau_s--> STN
                                          --inhibits, after tau_g--> GPe
```

## Scores so far

**13 of 17 checks pass, and our circuit doesn't show the tremor yet.** We wrote the checks down before the first run with the paper's
values, from statements in its text. We had seen its figures by then, but no limit comes from reading a plot. A check passes only if it
passes on all five seeds (0 to 4). A seed changes the starting state and nothing else.

SNR1 is the paper's measure of tremor: the highest power between 4 and 8 Hz, over the mean power from 3 to 30 Hz. We count 3.7 or more as
tremor, the critical value the paper cites from a study in patients.

| | Paper's text | Ours, over the five seeds | Checks passed |
| --- | --- | --- | --- |
| **Fig. 2** normal state | all cells fire steadily | STN 44 to 45 spikes/s, GPe 25; SNR1 at most 0.37 | 4 of 4 |
| parkinsonian state | STN and GPe burst at around 6 Hz | STN steady at 46 to 53 spikes/s, GPe silent; SNR1 at most 0.07 | **0 of 3** |
| STN output to the feedback neuron cut | STN almost steady, GPe silent | STN 47 spikes/s, GPe silent | 3 of 3 |
| feedback neuron cut off from STN and GPe | both fire steadily | STN 27 spikes/s, GPe 54 | 4 of 4 |
| **Fig. 3** SNR1 as the dopamine parameter s1 goes from 1 to 2 | falls, to less than 1 | at most 0.12 at s1 = 1, and at most 0.13 at s1 = 2 | **2 of 3** |

The four misses are one thing: with the parkinsonian values, our STN and GPe don't burst. They fail on every seed. We're still looking for why.

What we know about our side:

- **The passes say little.** Steady firing is what most of them ask for, and in every Fig. 2 state our cells either fire steadily or are silent.
- **There is a weak rhythm nearby.** In the Fig. 3 runs, SNR1 is about 3 at s1 = 1.15, and 0.6 to 2.2 from there up to s1 = 1.4. At
  s1 = 1.5 it's 2.9 to 4.2 on three of the five seeds. One of the 105 points is above 3.7.
- **The potential we filled in doesn't decide it.** With `V_SF` at -90 mV instead of -85, the same three checks of Fig. 2 fail, and one more of
  Fig. 3 (1 of 3 pass). We tried only these two.
- **Nor do the other choices we varied:** half the time step, windows of 0.8 s, the other way of averaging the windows, and `g_SF` at 0.5 in the normal
  state. The same checks fail (we tried the 0.8 s windows on both figures, and the rest on Fig. 2).
- **A guess we haven't tested:** our feedback neuron fires at about 135 spikes/s, and its inhibition of the GPe fades slowly. It may build up and keep the GPe silent.
- **The code has had a second look.** An AI agent that hadn't worked on it wrote the parkinsonian circuit again from the paper. From the same
  starts, the two agree to within 0.003 mV over 11.2 s. That checks our code, not how we read the paper: a choice both share would show up in both.

**Not run yet:** Figs. 4 to 8 (the dopamine plane, calcium and AHP currents, slower and faster calcium, the two delays, and the relay neuron). Their
code is in the panels file.

The runs are from December 25, 2026, in double precision. To repeat both for one seed (25 simulations of 11.2 s, about a minute of
processor time):

```bash
uv run python -c "
from adapters import dovzhenok2012_panels as p
config = dict(v_sf=-85.0, dt_ms=0.01, window_s=0.82, average='ratios', normal_g_sf='listed')
for panel in (p.fig2, p.fig3):
    t = panel(config, seed=0)['features']
    print(*zip(t['x'], t['y']), sep='\n')"
```

## Try it

```python
from plants.parkinsons.dovzhenok2012 import PARKINSONIAN, Circuit, random_start, simulate, snr

c = Circuit(PARKINSONIAN, V_SF=-85.0)
v = simulate(c, random_start(c, seed=0), 8200.0, skip_ms=3000.0)   # mV, every 0.1 ms: STN, GPe, feedback
print(snr(v[:, 0], sample_ms=0.1))                                 # SNR1 to SNR4 of the STN voltage
```

**Stimulation is our addition:** the paper has none. `DovzhenokPlant` gives the circuit the shared `Plant` interface, and needs an `STNCurrent`: pulses of
current into the STN neuron. You give its sign, ranges and starting settings, and we fill in none of them. One neuron stands for a whole
area here, so a controller's result would say as much about that choice as about the model.

## What we didn't find, and chose ourselves

| | Ours |
| --- | --- |
| reversal potential of the STN's synapse onto the feedback neuron (`V_SF`) | no default, you give it. Our runs use -85 mV, the printed value for the same synapse onto the relay neuron |
| integration method and step | fixed-step RK4 at 0.01 ms; the delayed values come from a cubic between stored steps |
| starting state | voltages from -80 to -50 mV and calcium from 0 to 1, both at random; gates at their steady state, synapses closed, also before time 0 |
| exact length of the "around 0.8 s" windows, and the sample period | ten windows of 0.82 s, which fill the paper's 8.2 s; a sample every 0.1 ms |
| how the burst frequency is read | the highest point between 3 and 8 Hz of the spectrum of all 8.2 s |
| steps of the sweeps, and some of their ranges | `GRID` in the panels file |

And where we picked one way to read it:

| | Ours |
| --- | --- |
| Table 1's synapse values | each column goes with the cell that sends |
| the feedback neuron's two synapses | one variable each, because they open and close at different speeds |
| the STN's AHP conductance | 8.46 in the parkinsonian state and 4.23 in the normal one, as the text gives them |
| the STN's strength onto the feedback neuron | 0.25 in `NORMAL`; `dopamine(s1, s2)` keeps it at 0.5 |

## Files

| File | Holds |
| --- | --- |
| `params.py` | every constant with its source; the normal and parkinsonian strengths; `dopamine(s1, s2)`; the two cuts |
| `model.py` | the equations, compiled with numba: `Network`, `simulate`, `simulate_many` |
| `snr.py` | the paper's four tremor measures, SNR1 to SNR4 |
| `controlled.py` | `DovzhenokPlant`, the shared `Plant` interface |

[`adapters/dovzhenok2012_panels.py`](../../../adapters/dovzhenok2012_panels.py) runs the comparisons. Tests: `test_dovzhenok2012.py` here and
`tests/test_dovzhenok2012_panels.py`. They check the code (the equations against a second writing, the delays, the integrator's order, the
measures on known signals), not the paper's results.
