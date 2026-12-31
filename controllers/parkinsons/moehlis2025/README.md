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
