# plants/parkinsons/pavlides2015

**in progress. a difference here may well be ours, not the paper's.**

The resonance and feedback models of Pavlides, Hogan & Bogacz (2015), "Computational Models Describing Possible
Mechanisms for Generation of Excessive Beta Oscillations in Parkinson's Disease", *PLOS Computational Biology*
11(12):e1004609 (CC BY 4.0): four delayed firing-rate equations for the subthalamic nucleus (S), the
external globus pallidus (G) and a cortical excitatory and inhibitory population (E, I). Both ask
where parkinsonian beta comes from. In the **resonance** model the cortex generates it and the
STN-GPe loop resonates; the **feedback** model adds a delayed connection from the STN back to the
cortex. Our implementation, written from the paper alone. We haven't opened the authors' code.

**Status: being checked.** Going off the paper, 33 of our 38 checks pass ([scores](#how-far-we-got)).

```
tau_S S' = F_S( w_CS E(t - T_CS) - w_GS G(t - T_GS) ) - S
tau_G G' = F_G( w_SG S(t - T_SG) - w_GG G(t - T_GG) - Str ) - G
tau_E E' = F_E(-w_SC S(t - T_SC) - w_CC I(t - T_CC) + C ) - E
tau_I I' = F_I( w_CC E(t - T_CC) ) - I
```

`F` is the sigmoid our `holgado2010` plant already has, so it's shared. The STN-GPe half is the same
kind of model too, with other values (tau_S 12.8 and tau_G 20 ms, B_S 10 and B_G 20 spk/s).

| File | Holds |
| --- | --- |
| `params.py` | every constant with its source; the two printed sets of the 15 fitted parameters |
| `model.py` | the equations (`RateNetwork`, `simulate`), any number of lanes at once, and `block` for the paper's lesions |
| `stability.py` | linear stability of the full and the reduced model (Figs. 5 and 6) |
| `controlled.py` | `PavlidesPlant`, the shared `Plant` interface |

```python
from plants.parkinsons.pavlides2015 import feedback, simulate
t_ms, rates = simulate(feedback(), 1000.0)   # rates[time, (S, G, E, I), lane] in spk/s
```

**The fitted parameters have no defaults.** `resonance()` and `feedback()` return the two sets in the
caption of Fig. 3.

What we chose:

- **Which set goes with which model.** The resonance model has no connection from the STN to the cortex (w_SC = 0), so
  it gets the set with w_SC = 0, and the feedback model gets the other. `"by_panel"` is the other way round.
- **Integration.** The paper uses MATLAB's DDE23; we didn't find its tolerance. We take RK4 at 0.1 ms with
  interpolated delays.
- **Start.** We didn't find the history before t = 0. We start from zero (`history`).
- **Measuring.** We didn't find how long the runs were or where they were measured. Ours last 3 s, and we measure the last second.
- **Blocking a connection** sets its weight to 0. For w_CS the STN also gets a constant input that replaces the
  cortex's average, as the paper describes.
- **Stimulation.** The paper has none. `PavlidesPlant` needs a `DBSDrive`: the gain, its sign, the
  ranges and the starting settings are yours to give, and we fill in none of them. A pulse train enters
  as its time average, because a rate model has no single pulses.
- **No noise.** Runs with different seeds are identical, so seeds say nothing about robustness here.

## How far we got

The checks come from the paper's text and captions, none from a value read off a plot. We wrote them and their
margins down before the first run.

| Part of the paper | Checks passed |
| --- | --- |
| Fig. 3, resonance model: its rhythm, and each connection blocked | 7 of 9 |
| Fig. 3, feedback model: the same | 8 of 9 |
| Fig. 5: how strong each loop has to be to oscillate alone, and how fast | 10 of 12 |
| Fig. 6A: frequency against the long loop's delay | 3 of 3 |
| Fig. 6C: when the reduced linear model oscillates | 2 of 2 |
| Fig. 4: the paper's fit, run again | 3 of 3 |
| **All** | **33 of 38** |

**Fig. 3.** Beta's size after a block, as a percentage of the intact model's (maximum minus minimum). "Weaker" had to be at most
50% in both areas, "about the same" 75 to 125%, and "stops" at most 5%.

| | Paper | Ours, resonance: STN, GPe | Ours, feedback: STN, GPe |
| --- | --- | --- | --- |
| Frequency, intact | 15 Hz resonance, 12 Hz feedback | 14.9 Hz | 12.0 Hz |
| STN to GPe blocked | weaker | **106, 0** | 27, 0 |
| GPe to STN blocked | weaker | **102, 144** | 14, 8 |
| Cortex to STN blocked | weaker | 0, 0 | 0, 0 |
| Striatum to GPe blocked | about the same | 93, 99 | 100, 101 |
| STN to cortex blocked | no change in resonance, stops in feedback | 100, 100 | **94, 86** |

Bold is where we miss. Blocking the striatum also raises the GPe's mean rate in both models, as in the paper. With the
STN to GPe connection blocked, nothing that varies reaches the GPe, so only the STN's number tests anything there.

**Firing rates.** Table 2 has the rates the models were fitted to. We wrote no check for them beforehand, so they aren't in the
score, but ours are off. Minimum / mean / maximum, spk/s:

| | Table 2 | Ours, resonance | Ours, feedback |
| --- | --- | --- | --- |
| STN | 5 / 65 / 125 | 18 / 83 / 173 | 4 / 33 / 108 |
| GPe | 45 / 100 / 155 | 37 / 78 / 135 | 29 / 85 / 176 |

**Fig. 5.** In the linear model, our long loop alone starts to oscillate at a weight of 1.28, where the paper has about 1.6 (we
allowed 0.1). Our cortical loop starts at 1.83, and the paper has 2 (we allowed 1.9 and up). The STN-GPe loop starts at 2.03.
The order of the loops, by weight and by frequency, passes.

**Fig. 6C.** We didn't find the product w_GS w_SG used there, so we took the feedback set's.

**Fig. 4.** We ran the fit again: 200 chains per model, 5,000 tries each, and then looked at the ten best sets of each. In all
ten resonance sets the cortex oscillates. In seven of the ten feedback sets, blocking the STN to cortex connection at least halves beta in
the STN. **Our three checks only count sets. They don't ask which sets need that connection, so 3 of 3 doesn't mean we match
Fig. 4.** We looked at that after the run, and it has no score. With the long loop's strength as sqrt(w_CS w_SC), the six sets
with a weak one (1.1 to 2.0) all need it by that measure, and one of the four with a strong one (about 9.9) does. That's what our search
found, with random starting points (the paper's were found by hand), our annealing settings and our range for C and Str (0 to 300; 0 to 30 in the paper).

**What we tried.** Half the time step, or a start from 50 spk/s, changes no result in Fig. 3. In 1 s runs measured over the last
half, the feedback model's check for a steady rhythm fails too, because the start-up is still in it. A second simulation of Fig. 3, written separately from
the paper, gives the same rates to 1e-10 spk/s. We haven't found the reason for the five misses yet.

**Settings.** `adapters/pavlides2015_panels.py`, float64. Fig. 3 and 6A: `{"assignment": "by_w_SC", "dt_ms": 0.1, "history": 0.0,
"t_ms": 3000, "window_ms": 1000}`, and `"model"` for Fig. 3. Figs. 5 and 6C: `{"assignment": "by_w_SC"}`. Fig. 4: `{"chains": 200, "evals": 5000,
"input_max": 300, "last_term": "one_sided"}`, seed 0, so chains 0 to 199 for each model, at a 0.25 ms step. Only the fit is random. The runs are from december 25 and 26,
2026. Since then one setting was renamed, and no calculation changed.

## Tests

`test_pavlides2015.py` and `tests/test_pavlides2015_panels.py` check the code (delays, signs, exact solutions, stability
against simulation), not the paper's results:

```bash
uv run pytest -q plants/parkinsons/pavlides2015 tests/test_pavlides2015_panels.py
```
