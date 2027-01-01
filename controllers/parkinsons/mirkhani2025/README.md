# controllers/parkinsons/mirkhani2025

Phase-locked stimulation (Mirkhani, McNamara, Oliviers, Sharott, Duchet & Bogacz 2025, J Neurosci 45:e2269242025, CC BY 4.0),
written from the paper. It's **being checked**: our scores so far are on
[the circuit's page](../../../plants/parkinsons/mirkhani2025/README.md#scores-so-far).

It gives one pulse each time the population's phase crosses a target phase, as long as more than 80% of a beta cycle
has passed since the last pulse.

- `PhaseLocked` is the controller. It reads a phase signal (rad) and switches stimulation on for one control period per
  pulse. The pulse size has no default, because we didn't find one in the paper.
- `PhaseTrigger` is the same rule for many recordings at once.

Only forward crossings count. That's our choice: with little synchrony, noise also moves the phase backward past the
target.

Tests: `tests/test_mirkhani2025_controller.py`.
