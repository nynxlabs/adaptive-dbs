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

## Patents

[US 12,329,532](https://patents.google.com/patent/US12329532) (University of Oxford) describes tracking a rhythm's phase, and checking whether a crossing of the target phase came too
soon after the one before. Our wait is similar, but counts from the last pulse. The paper also says that two of its authors have a pending patent
application on its subject.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
