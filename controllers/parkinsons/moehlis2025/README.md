# controllers/parkinsons/moehlis2025

The event-triggered desynchronizing stimulus of Moehlis, Zimet & Rajabi (2025), written from
[arXiv 2509.19531](https://arxiv.org/abs/2509.19531) (CC BY 4.0). It's **built, not compared** with the paper yet: see
[the circuit's page](../../../plants/parkinsons/moehlis2025/README.md).

- `inputs.py` turns a phase response curve into one cycle of stimulus: the optimal input (a two-point
  boundary value problem, solved by shooting) and two closed-form approximations, scaled to the optimal input's
  energy.
- `event.py` plays that cycle when the average voltage rises through -30 mV, then waits for the next
  crossing.

We didn't find the first guess or the integrator of the shooting method in the paper. We scan the unknown starting
value, refine every solution, and keep the one with the lowest cost. The controller needs a plant with a
`mean_voltage` signal and signed `amplitude`; `plants/parkinsons/moehlis2025/` is the one it was made for.

Tests: `tests/test_moehlis2025_controller.py`.

## Patents

[US 9,352,155](https://patents.google.com/patent/US9352155) (Moehlis, Wilson & Netoff) describes computing a stimulus from neurons' phase response curve with a
Lyapunov exponent, close to what `inputs.py` does. [US 10,071,248](https://patents.google.com/patent/US10071248) describes a related method that measures the curve with electrodes.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
