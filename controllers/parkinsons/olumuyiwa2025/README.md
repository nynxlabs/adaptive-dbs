# controllers/parkinsons/olumuyiwa2025

> **in progress. a difference here may well be ours, not the paper's.**

The controller of Olumuyiwa & Kumar (2025), ACC 2025 ([doi](https://doi.org/10.23919/acc63710.2025.11107763)). It reads how fast the inhibitory
cells fire, and sets the strength of pulses that force the order in which cells fire. In our own code and words, from the NIH author
manuscript ([PMC13179481](https://pmc.ncbi.nlm.nih.gov/articles/PMC13179481/)) alone. We haven't opened any code for it.

**Status: built, not compared with the paper yet.** It runs in the tests on [its circuit](../../../plants/parkinsons/olumuyiwa2025/README.md). Its
comparisons (Figs. 7 and 8) wait for two things: how far apart the cells sit on their grid, which decides how many of them the pulses
reach and which we didn't find in the paper, and the firing rates of our circuit, which don't match yet.

```python
from controllers.parkinsons.olumuyiwa2025 import TwoWayPI
```

`TwoWayPI` acts once per cycle of 5 s with pulses and 1 s without. It's a proportional-integral (PI) controller, with a term that
keeps the integral from running away while the amplitude is at its limit (Eq. 12). The amplitude has a sign: a positive one
pulls the cells apart, a negative one brings them together, each at its own frequency. With limits of 0 and up it only pulls them apart.

What you give it, or we chose:

| | |
| --- | --- |
| unit of time in the integrals | no default: `dt` is one cycle in the units of the time constants. We didn't find it. Our draft runs count cycles (`dt=1`) |
| sign of the error | target minus measured rate, which goes with the paper's negative gain |
| lower amplitude limit of the first controller (Fig. 7) | 0 in our draft runs. We didn't find it |
| when the first controller stops | once the mean weight is under 40 mV (`stop_below_mv`). Only a simulation has that signal |

`adapters/olumuyiwa2025_panels.py` has the code for both comparisons. Tests: `tests/test_olumuyiwa2025_controller.py`.
