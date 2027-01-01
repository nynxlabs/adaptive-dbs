# controllers/parkinsons/zimet2025

Optimal chaotic desynchronization with a limit on the stimulus's size (Zimet, Rajabi & Moehlis 2025, Front Netw
Physiol 5:1646391, CC BY 4.0), written from the paper and its supplement. It's **being checked**: our scores so far are
on [the circuit's page](../../../plants/parkinsons/zimet2025/README.md#how-it-compares-so-far).

```python
from controllers.parkinsons.zimet2025 import EventTriggeredStimulus, OptimalStimulus, optimal_stimulus, staircase
```

- `optimal_stimulus(prc, beta, u_max)` finds one cycle of the stimulus: the most growth of a small phase
  difference between two neurons for the least energy, with |u| <= `u_max`, leaving a neuron that starts at phase 0
  on time at the end. It needs only the neuron's phase response curve (`adapters/phase_response.py`) and returns an
  `OptimalStimulus`.
- `EventTriggeredStimulus` plays any stored cycle each time the mean voltage crosses a threshold, on any plant that
  records such a signal and takes a signed amplitude. `staircase` turns a stimulus into its commands. Neither depends
  on how the stimulus was found.

`beta`, the threshold and the trigger rule have no defaults, and without a `u_max` there's no limit. The paper uses
-30 mV. We read the trigger as an upward crossing (`trigger="crossing"`); `trigger="above"` starts a cycle whenever the
voltage is above the threshold and none is playing.

We didn't find numerics for the shooting method in the paper. Ours scan the starting co-state over a fixed grid, refine
every solution and keep the cheapest. A solution outside the grid, or two inside one grid cell, would be
missed; `roots` says how many were found.

The stimulus isn't charge balanced, which the paper notes as well.

Tests: `tests/test_zimet2025_controller.py`.

## Patents

[US 9,352,155](https://patents.google.com/patent/US9352155) (Moehlis, Wilson & Netoff) describes computing a stimulus from neurons' phase response curve with a
Lyapunov exponent, as `optimal_stimulus` does. [US 10,071,248](https://patents.google.com/patent/US10071248) describes a related method that measures the curve with electrodes.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
