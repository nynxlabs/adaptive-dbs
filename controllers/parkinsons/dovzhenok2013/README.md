# controllers/parkinsons/dovzhenok2013

> **in progress. a difference here may well be ours, not the paper's.**

**The delayed feedback of Dovzhenok, Park, Worth & Rubchinsky (2013,** PLoS ONE 8:e58264, CC BY 4.0,
[doi](https://doi.org/10.1371/journal.pone.0058264)**), without the circuit it was made for.** At each electrode, it filters the recorded signal around one
rhythm, takes the difference between two delayed copies, and turns that into a current that can't go past a limit.

**State: built, parts only.** The paper's network [can't run here yet](../../../plants/parkinsons/dovzhenok2013/README.md#whats-missing), so the feedback
hasn't been compared with the paper and there are no scores. It sends a continuous current, and the shared interface takes pulses, so it
doesn't pair with the other circuits through the adapter.

## Try it

`DelayedFeedback` works on any simulated signal, one step at a time:

```python
import numpy as np
from controllers.parkinsons.dovzhenok2013 import DelayedFeedback

loop = DelayedFeedback(period_ms=100.0, tau_s_ms=50.0, C1=0.04, K_f=45.0, dt_ms=0.5)   # the settings of Fig. 4
for n in range(1000):
    signal = np.array([np.sin(2 * np.pi * n * 0.5 / 100.0)])   # your circuit's signal at this step
    loop.observe(signal)
    current = loop.current(0.5)                                # what to send during the next step
print(current)
```

For many electrodes or runs at once, pass arrays. How the current spreads to nearby cells belongs to the circuit.

## Settings

| Setting | What it is | Default |
| --- | --- | --- |
| `period_ms` | the rhythm's period without stimulation, which the filter is tuned to | none |
| `tau_s_ms` | the delay of the first copy | none |
| `tau_ms` | how much later the second copy is | half a period, as in the paper |
| `damping_per_ms` | how wide a band the filter lets through | 2 pi / period, as in the paper |
| `C1`, `K_f` | how steeply the current follows the signal, and its limit | none |

**What we chose:** time is in ms, and the size of `C1` depends on that. Before the delays have filled up, the missing past counts as zero.

Tests: `tests/test_dovzhenok2013_controller.py`. They check the code against the paper's equations, not its results.

## Patents

[US 8,000,796](https://patents.google.com/patent/US8000796) (Forschungszentrum Jülich) describes filtering, delaying and amplifying the measured activity and feeding it back through one
electrode. This feedback does those steps, then subtracts and bounds the signal too. The patent was filed in 2005.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
