# controllers/parkinsons/moehlis2026

Optimal chaotic desynchronization with no net charge and a limit on the stimulus's size (Moehlis, Zimet & Rajabi 2026, Front
Control Eng 7:1988350, CC BY 4.0), written from the paper and its supplement. It's **being checked**: our scores so far are on
[the circuit's page](../../../plants/parkinsons/moehlis2026/README.md#how-it-compares-so-far).

- `charge_balanced_stimulus(prc, beta, u_max)` finds one cycle of the stimulus: the most growth of a small phase
  difference between two neurons for the least energy, with |u| <= `u_max`, zero net charge, and a neuron that starts
  at phase 0 on time at the end. It needs only the phase response curve (`adapters/phase_response.py`).
- `matched_without_charge_balance(stimulus)` finds the optimum without charge balance that grows a difference equally
  fast, by changing `beta`: the paper's way to price charge balance.

To play the cycle in a closed loop, use `staircase` and `EventTriggeredStimulus` from [zimet2025](../zimet2025/README.md), which
also solves the problem without charge balance. Zero charge holds for whole cycles: a run that stops mid-cycle
leaves some over, and so does a cycle whose last 0.05 ms step gives way to the next one.

`beta` has no default, and without a `u_max` there's no limit. The paper gives its Newton iteration; we didn't find a first
guess. Ours scans both starting co-states over a fixed grid and keeps the cheapest solution. One outside the grid would be
missed, and `roots` says how many were found.

Tests: `tests/test_moehlis2026_controller.py`.
