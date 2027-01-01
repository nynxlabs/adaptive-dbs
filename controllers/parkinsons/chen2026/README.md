# controllers/parkinsons/chen2026

> **in progress. a difference here may well be ours, not the paper's.**

Two controllers of DBS frequency from Chen, Zhao, Zhang, Shen, Liu, Lv & Chen, "Fuzzy Adaptive Proportional-Integral Control
for Closed-Loop DBS in PD" (2026, Data Research 10(1):58, CC BY 4.0, [doi](https://doi.org/10.31058/j.data.2026.10106)),
on the shared interfaces (`adapters/`). Both read beta power and set the frequency between 5 and 150 Hz.

| Controller | Does |
| --- | --- |
| `IncrementalPI` | proportional–integral (PI) control: each update moves the frequency by how far beta is from a target, and by how fast that changes (Eq. 3) |
| `FuzzyAdaptivePI` | the same, with both gains adjusted at every update by 49 if-then rules (`FuzzyGains`, Table 2) |

**State: built, not compared with the paper yet.** We've tested both on made-up signals only. They haven't run on the paper's circuit: that's
[Kumaravelu et al. 2016](../../../plants/parkinsons/kumaravelu2016/README.md), with this paper's own values for three of its conductances. A
person still has to check our readings of that circuit's figures first.

The paper also compares a fuzzy controller without PI. We haven't found how it turns its inputs into a frequency, so we haven't built it.

Everything here comes from the paper. We haven't looked for the authors' code.

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| the time between updates | 0.1 s, as often as our circuit reports beta |
| the positions of the seven fuzzy sets, as numbers (Fig. 7 draws them) | evenly spaced for now; before the first run, a person reads them off the figure |
| how the fuzzy result becomes one number | the centroid; the mean of the maxima is the other option |
| whether each gain change is added to the first gains or to the last ones | the first ones |
| how beta power is computed and scaled | the circuit's own spectrum over 13–35 Hz, scaled so that constant DBS at 130 Hz gives 110, as the paper defines its target |
| which cortex-to-striatum path weakens with the disease | the direct one, as in the circuit |
| the DBS pulse, and how advanced the disease is (`pd`) | the circuit's own pulse, and `pd` = 1 |

**The direction is our own choice too:** beta above the target raises the frequency (`output_sign` -1). `output_sign` +1 turns it around. How fast the error changes is cut off at ±1,350 per second, from the
paper's section 3.3.

The controllers' choices are required arguments, with no defaults.

- The circuit's settings, the targets and the scores are in `adapters/scenarios/chen2026.py`.
- `adapters/chen2026_panels.py` runs the comparisons. It refuses to start on the real circuit until its config has a dated note that three things are
  settled: the circuit, the direction above and the positions of the fuzzy sets.
- Tests: `tests/test_chen2026.py`, on made-up inputs.

## Try it

On the toy plant, which isn't a model of anything, so its numbers mean nothing:

```python
from adapters import Adapter, SignalNeed
from controllers.parkinsons.chen2026 import IncrementalPI
from plants.mock.plant import MockConfig, MockPlant

pi = IncrementalPI(SignalNeed("beta_power", "a.u."), 110.0, output_sign=-1, update_period_s=0.1, beta_scale=1.0)
trace = Adapter(pi, MockPlant(MockConfig(beta_off=150.0), 0)).run(10.0, 0)
print(trace.signal("beta_power")[-5:])
```
