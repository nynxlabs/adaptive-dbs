# Studies on the twin

Questions we ask on the twin, the GPU rewrite of the Fleming network, because the original is too slow
for them. [PARITY.md](../PARITY.md) says how far the twin matches the original. The states mean the
same as on the [Parkinson's page](../../../../docs/parkinsons.md).

| Study | Asks | State | Script |
| --- | --- | --- | --- |
| Drive levels | how the cortical drive sets the firing rate and the beta peak | results published | `drive_levels.py` |
| Scenario 2 against the original | does the closed loop behave the same in one scenario of the self-tuning paper? | being checked | `selftuning.py`, `compare_table2.py` |
| Table 2 rerun | the self-tuning paper's Table 2, over 16 seeds | being checked | `selftuning.py`, `table2_queue.sh` |
| Gap tests | which settings the self-tuning paper leaves open matter | being checked | `gaptests.py`, `gaptests_queue.sh` |
| Biswas & An 2024: gap tests | the same question for the Biswas & An controllers | being checked | `biswas2024.py` |
| Biswas & An 2024: drive x ramp sensitivity map | how the drive and the controller's ramp speed act together | being checked | `biswas2024.py` |

The self-tuning paper is Fleming, Orłowski, Lowery & Chaillet (2020).

## Drive levels

8 seeds, 5 s each, no stimulation, float64, against the original model on one seed.

- The cortical firing rate agrees at every drive we ran on both: within 0.3 spikes/s from 0.215 to
  0.220 nA, and within 0.6 of the nearer of the original's two readings above that.
- The beta peak agrees from 0.218 nA up (16 Hz there, 26 Hz at the default 0.245 nA). At 0.215 nA the
  twin peaks at 15 Hz and the original at 10–11 Hz. One seed over 2 s is noisy there, so settling it
  needs more seeds of the original.

This study and scenario 2 ran before a fix on dec 11 2026: the twin still added membrane noise after
the steady state, which the original doesn't. The later studies use the fixed twin.

## Table 2 rerun plan

Agreed on dec 11 2026, before the runs:

- **Runs:** seeds 0–15, scenarios 1–3 with Table 2's controllers, 130 s each, with 0.218 nA as
  scenario 2's low drive. Scenario 2 also runs at 0.212 and 0.2195 nA on seeds 0–3.
- **Sealed:** nothing is scored until the twin passes the 16-seed check against the original (step (c)
  in [PARITY.md](../PARITY.md)) at the precision the runs used. The scripts enforce this. Runs at a
  precision that fails are thrown away unscored.
- **Scoring:** every 20 ms step of the 130 s. The error is the relative signed MSE, as a percentage of
  the same seed's run without stimulation (scenario 3 uses scenario 1's). The power is Z(t) I² f PW. We
  report the mean, sd and range over the seeds.

float32 failed that check and float64 passed (dec 12 2026), so the float32 runs were set aside unscored
and the plan ran in float64.
