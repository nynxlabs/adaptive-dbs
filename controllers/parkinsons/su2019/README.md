# controllers/parkinsons/su2019

> **in progress. a difference here may well be ours, not the paper's.**

The controller of Su, Kumaravelu, Wang & Grill, "Model-Based Evaluation of Closed-Loop Deep Brain Stimulation Controller to Adapt to
Dynamic Changes in Reference Signal" (2019, Front Neurosci 13:956, CC BY 4.0, [doi](https://doi.org/10.3389/fnins.2019.00956)),
on the shared interfaces (`adapters/`).

| Piece | Does |
| --- | --- |
| `FrequencyPI` | proportional–integral (PI) control of DBS frequency: after each pulse it reads beta power, and moves the frequency by how far beta is from a target and by how fast that changes. 5 to 200 Hz, with the paper's gains (Eq. 8 and 15) |
| `car_tuning.py` | the paper's way to pick gains: fit a simple linear model of how beta follows the frequency (Eq. 1–7), then check which gains keep the loop stable (Eq. 9–14) |

**State: built, not compared with the paper yet.** We've tested it on made-up plants only. It hasn't run on the paper's circuit, which is
[Kumaravelu et al. 2016](../../../plants/parkinsons/kumaravelu2016/README.md). Two things have to happen first:

- a person checks our readings of that circuit's figures;
- the circuit reports beta the way this controller needs it. It now gives one value every 0.1 s, over the last 1 s. The controller
  steps every 1 ms, and the paper uses the last 0.1 s. Until then, the adapter refuses to pair them.

Everything here comes from the paper. We haven't opened the authors' code.

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| how beta power is scaled | left to the circuit, so the target has to be on the circuit's own scale |
| which nucleus gets the pulses, and their amplitude and width | left to the circuit, or set with `on_settings` |
| when exactly an update happens | one 1 ms step after the pulse that ends the interval |
| the start values and the largest order of the linear fit | zero, with a wide prior (`p0`), and up to 6 terms of each kind |
| the fitted coefficients as numbers, and how the gains were picked among the stable ones | we use the paper's gains, and haven't worked them out again |
| the phase of the sine targets | starts in the middle, rising |

**The direction is our own choice too:** we take the error as beta minus target, so beta above the target raises the frequency.

- The targets and scores are in `adapters/scenarios/su2019.py`. `adapters/su2019_panels.py` runs the comparisons for this paper and for
  [Zhu et al. 2021](../zhu2021/README.md), and refuses to start until the circuit is named.
- Tests: `tests/test_su2019_zhu2021.py`, on made-up plants.

## Try it

On the toy plant, which isn't a model of anything, so its numbers mean nothing:

```python
from adapters import Adapter, SignalNeed
from controllers.parkinsons.su2019 import FrequencyPI
from plants.mock.plant import MockConfig, MockPlant

pi = FrequencyPI(SignalNeed("beta_power", "a.u."), 110.0)
trace = Adapter(pi, MockPlant(MockConfig(beta_off=150.0), 0)).run(10.0, 0)
print(trace.signal("beta_power")[-5:])
```
