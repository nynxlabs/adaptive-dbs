# plants/parkinsons/bahadori2023

> **in progress. a difference here may well be ours, not the paper's.**

The basal ganglia and thalamus network of Bahadori-Jahromi, Salehi, Madadi Asl & Valizadeh (2023), Front Hum Neurosci 16:1013155
(CC BY 4.0, [doi](https://doi.org/10.3389/fnhum.2022.1013155)). It has 481 spiking cells: 85 D1 and 85 D2 striatal neurons, 137 STN, 17 GPe, 17 GPi and
140 thalamic, in a normal and a parkinsonian (PD) state. Stimulation goes into the STN. We wrote it from the paper and its supplement, and
haven't opened any code of the authors'.

**State: being checked.** We've only compared it without stimulation so far. Its [controller](../../../controllers/parkinsons/bahadori2023/README.md) hasn't been
compared yet.

## Values we searched for

We didn't find ten numbers the network needs in the paper. They have no default, so you have to give them:

| Required | Meaning | Our best so far |
| --- | --- | --- |
| `a_stn`, `b_stn` (1/ms) | how fast the STN's synapses open and close | 0.455, 0.516 |
| `a_gp`, `b_gp` (1/ms) | the same for GPe and GPi | 4.23, 0.0817 |
| `a_msn`, `b_msn` (1/ms) | the same for the striatum | 4.89, 0.0527 |
| `e_exc`, `e_inh` (mV) | reversal potentials of the synapses | 6.82, -73.9 |
| `i_ctx` (pA/um²) | the cortex's drive to the striatum | 19.5 |
| `dbs_scale` (pA/um² per mA) | how strongly the stimulation current acts on a cell | 40 |

```python
from plants.parkinsons.bahadori2023 import BahadoriPlant, Gaps

gaps = Gaps(a_stn=0.455, b_stn=0.516, a_gp=4.23, b_gp=0.0817, a_msn=4.89, b_msn=0.0527, e_exc=6.82, e_inh=-73.9, i_ctx=19.5)
plant = BahadoriPlant({"gaps": gaps, "state": "pd", "dbs_scale": 40.0}, seed=0)
```

We tried 400 sets of the first nine, and scored each on the paper's six firing rates, its 20 Hz peak, and how much weaker beta is in the
normal state. We kept the best three, which are close to each other. The stimulation scale is the smallest we tried where the STN follows
130 Hz stimulation. Many other sets may fit better: we stopped at a budget we'd set beforehand.

`python -m adapters.bahadori2023_panels calibrate --out gaps.yaml` repeats the search. With the baseline runs below it takes about 11 hours of processor time.

## Scores so far

**4 of 12 checks pass**, and it's the same four for all three sets. The checks come from numbers and statements in the paper's text. None comes from reading a plot.
How close is close enough was our choice. Ours is the best set: the mean of three seeds (0, 1, 2), each with 10 simulations of 10 seconds, on
December 25, 2026, in double precision.

| | Paper | Ours | We allow |
| --- | --- | --- | --- |
| Normal: STN rate | 12 Hz | 21.5 | 10.8 to 13.2 |
| Normal: GPe rate | 60 Hz | 82.5 | 54 to 66 |
| Normal: GPi rate | 20 Hz | **19.6** | 18 to 22 |
| PD: STN rate | 19 Hz | **19.5** | 17.1 to 20.9 |
| PD: GPe rate | 32 Hz | 39.3 | 28.8 to 35.2 |
| PD: GPi rate | 28 Hz | 49.1 | 25.2 to 30.8 |
| PD: STN peak | about 20 Hz | 35.0 | 17 to 23 |
| PD: GPe peak | about 20 Hz | **21.7** | 17 to 23 |
| PD: GPi peak | about 20 Hz | 25.1 | 17 to 23 |
| Normal beta over PD beta: STN | hardly any peak in the normal state | 0.69 | up to 0.5 |
| Normal beta over PD beta: GPe | the same | **0.23** | up to 0.5 |
| Normal beta over PD beta: GPi | the same | 1.34 | up to 0.5 |

Bold is a pass. The passes say less than they look, because the search aimed at these rates and peaks. From normal to PD, our GPe slows down and our GPi speeds up, as in
the paper. Our STN slows down a little, and the paper's speeds up.

**We're still looking for why the rest differ.** We'd written down that we'd run no stimulation until a set passed all six rates and the STN peak, so
there are no stimulation results. Things on our side that could matter:

- **Our striatum is silent.** With the cortex's drive our search settled on (about 20), its cells stop firing within the first few milliseconds. Alone, one only fires
  steadily above a drive of 28. So two of the three connections that change in PD, the ones from the striatum, do nothing in our version. That may explain part of the misses.
  The striatum also rests on seven more choices of ours (below).
- **The STN's 35 Hz is an average of two peaks.** In each of the best set's simulations, the highest point is at either 21 or 42 Hz, and 42 is twice 21. So the rhythm
  itself is near the paper's 20 Hz. We picked the measure before the runs, so the check stays failed. The GPi's 25.1 and the GPe's 21.7 mix the two in the same way.
- **The thalamus hardly follows its input,** also in the normal state: about 5% of the pulses give exactly one spike. That has to improve before we score the controller.
- The search may have missed better values, and it only looked at two seconds of each network.
- The STN's calcium takes about 1.2 seconds to settle, and we leave out the first second.

To repeat the best set's first seed (a bit over half an hour of processor time):

```bash
uv run python -c "
from adapters.bahadori2023_panels import baseline
gaps = dict(a_stn=0.45461585679719196, b_stn=0.5160358634836029, a_gp=4.2256716633782245, b_gp=0.0816691088127009,
            a_msn=4.889100583074676, b_msn=0.05265687039506928, e_exc=6.824581373080058, e_inh=-73.87561640711527, i_ctx=19.547530238135636)
t = baseline(dict(gaps=gaps, n_sims=10, run_s=10, transient_ms=1000, workers=4), seed=0)['features']
print(*zip(t['x'], t['y']), sep='\n')"
```

## Our other choices

Options in `code` switch them. Three of them are changes of ours to the paper's equations and tables: the units of Tables 3 and 4, the
voltage that drives the synaptic current, and the direction of the thalamic h and r.

| | Ours |
| --- | --- |
| Units of Tables 3 and 4 | conductances in nS/um², like Table 1 |
| Synaptic current | driven by the receiving cell's voltage |
| Thalamic h and r | fall as the voltage rises (`th_inactivation`) |
| Table 2's Q | Eq. 3's phi |
| Striatal leak, K and Na currents | the STN's conductances and reversal potentials, with phi = 1 |
| Other striatal currents | exponent 1; a gate whose time constant we didn't find follows the voltage at once |
| Stimulation pulses | rectangular, 5 ms long (`pulse: width`); `equation` and `biphasic` are the others |
| Biphasic pulses | each is cut off where the next one starts |
| Wiring | each pair connects at random with its Table 1 probability; no GPe cell connects to itself |
| Start | voltages spread from -70 to -50 mV, first second left out, no noise |
| Numerics | exponential Euler for the voltage, forward Euler for the rest, 0.01 ms; a spike is an upward crossing of 0 mV |
| Beta amplitude | the STN signal between 15 and 30 Hz, filtered forward in time only, rectified and averaged over each 50 ms |
| The controller's target | measured in our network, as the largest beta amplitude in the normal state, since our signal has no volts |

## Files

- `params.py`: the paper's constants, each with its table or equation, and `Gaps`.
- `model.py`: the equations and the numba integrator (`Network`).
- `controlled.py`: `BahadoriPlant`, the shared `Plant` interface. It reports beta amplitude (one value per 50 ms), the mean square current, and the
  STN, GPe and GPi signals at 1 kHz.
- `test_bahadori2023.py`: tests, on made-up values.
