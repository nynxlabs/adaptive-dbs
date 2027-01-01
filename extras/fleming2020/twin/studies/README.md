# Studies on the twin

> **in progress. a difference here may well be ours, not the paper's.**

Questions we ask on the twin, the GPU rewrite of the Fleming network, because the original is too slow
for them. [PARITY.md](../PARITY.md) says how far the twin matches the original. The states mean the
same as on the [Parkinson's page](../../../../docs/parkinsons.md).

| Study | Asks | State | Script |
| --- | --- | --- | --- |
| Drive levels | how the cortical drive sets the firing rate and the beta peak | results published | `drive_levels.py` |
| Scenario 2 against the original | does the closed loop behave the same in one scenario of the self-tuning paper? | being checked | `selftuning.py`, `compare_table2.py` |
| Table 2 rerun | the self-tuning paper's Table 2, over 16 seeds | being checked | `selftuning.py`, `table2_queue.sh`, `half_wave.py` |
| Gap tests | which settings the self-tuning paper leaves open matter | being checked | `gaptests.py`, `gaptests_queue.sh`, `variants_gpu.sh` |
| Biswas & An 2024: gap tests | the same question for the Biswas & An controllers | being checked | `biswas2024.py` |
| Biswas & An 2024: drive x ramp sensitivity map | how the drive and the controller's ramp speed act together | being checked | `biswas2024.py` |
| [Clinical rules](clinical-rules.md) | do two rules tested in people remove more beta than constant stimulation of the same power? (a third rule was run and isn't published yet) | being checked | `clinical_rules.py`, `clinical_rules_queue.sh`, `clinical_rules_follow.sh`, `clinical_rules_replay.sh` |
| [Clinical rules with bursts](clinical-rules.md#beta-in-bursts) | the same, while beta comes in bursts, and against each rule's own amplitudes played blind | being checked | `clinical_bursts.py`, `clinical_bursts_queue.sh`, `clinical_band.py` |
| [Clinical rules with a slow change](clinical-rules.md#beta-that-changes-slowly) | the same, while the drive switches every 30 s; the answer depends on which beta is counted | being checked | `clinical_slow.py`, `clinical_slow_queue.sh`, `clinical_band.py` |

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

## Scenario 2 against the original

The original model had run the first 64.3 s of scenario 2 on one seed. We ran the same stretch on the twin with 8
seeds (float32, low drive 0.218 nA). This wasn't planned beforehand, so it's a look, not a test.

| Controller | Measure | Original, 1 seed | Twin, 8 seeds: mean [min, max] |
| --- | --- | --- | --- |
| off | beta ARV, low drive, 0–10 s (µV) | 0.080 | 0.071 [0.067, 0.077] |
| off | beta ARV, high drive, 10–40 s | 0.229 | 0.233 [0.228, 0.242] |
| off | beta ARV, low drive, 40–64.3 s | 0.075 | 0.076 [0.073, 0.079] |
| self-tuning | signed error, % of off | 31.7 | 29.8 [27.4, 32.7] |
| self-tuning | power (µW) | 10.3 | 9.8 [9.3, 10.3] |
| P10 | signed error, % of off | 47.2 | 40.8 [37.3, 48.3] |
| P10 | power (µW) | 6.05 | 5.81 [5.63, 5.99] |
| P40 | signed error, % of off | 34.1 | 29.1 [26.3, 31.8] |
| P40 | power (µW) | 19.2 | 19.4 [19.1, 19.7] |

Most of it is inside the twin's range or at its edge. Without stimulation the original's beta is higher in the first
10 s than on any of the 8 seeds. Every error is a percentage of that run, so this changes them too.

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

## Table 2 results

The errors and powers are on [the controller's page](../../../../controllers/parkinsons/fleming2020selftuning/README.md#where-it-stands),
beside the printed ones. `half_wave.py` prints that table from the stored runs. More about them:

- **The GPU version isn't where the gap comes from, as far as we can see.** The original model had run the first 53 s of
  scenarios 1 and 3 and the first 70 s of scenario 2, on one seed. Over that stretch 17 of its 20 errors and
  powers are inside the twin's 16-seed range. The other three are self-tuning's power in scenario 1 (8.0 µW against
  8.3 to 9.7) and the signed errors of P10 (48.5% against 34.3 to 47.3) and P40 (36.5% against 26.4 to 34.4) in
  scenario 2.
- **Scenario 2's low drive hardly matters.** At 0.212 and 0.2195 nA (4 seeds each) the signed errors are within
  3 points of the same seeds at 0.218 nA.
- **More seeds:** 16–31 and 48–63, run later, move every signed error by 1.1 points at most and every power by 2%.

## Gap tests

Where we didn't find a setting in the paper, we picked one. Each test changes one of them and asks how Table 2 moves.
They're a way to see what matters, not a search for the best fit: **nothing here was adopted.** One more test isn't
shown, because its idea came from code without a license. We didn't adopt that one either.

**The rule,** written before the runs: a change *matters* for one of Table 2's 20 numbers if it moves the mean by more
than that number's sd over the 16 seeds. It's *closer* if the new mean is nearer the printed value, as a ratio.
Everything in this section uses the signed error, which was our main score at the time.

### Scoring the stored runs another way

| What we changed | What happened |
| --- | --- |
| the power formula (pulses) | the amplitude as if it never paused between pulses: 128 times higher, further off everywhere. Counting both halves of a two-sided pulse doubles it: closer for P26, for P40 and for self-tuning in scenario 2, further for the other six. The mean current squared, or scenario 3 with the impedance held at 0.5 kΩ or with the controller's output as the current: closer for at most one. None we tried comes close to all ten |
| the error (relative, signed) | half-wave: closer on 9 of 10, and the tenth hardly moves. In µV instead of relative to the target, signed: further off in scenario 1 (about 100%), the same elsewhere. Beta read at the start of each step, not the end: no change |
| the run without stimulation (same seed, whole run) | the mean over seeds instead: no change. Each segment on its own: further off in scenarios 1 and 2. Without the first 10 s: 1 to 3 points. Scenario 3 against scenario 1's targets: 18 to 27 points closer |

### Running it again with another setting

Seeds 0–15, each paired with a run of the same seed at our usual settings. These ran at `f64+cableds`, a faster precision
that passed the same checks ([PARITY.md](../PARITY.md)). The same settings at both precisions agree within one sd on
all 20 numbers.

| What we changed | Numbers that matter | What happened |
| --- | --- | --- |
| G4: the gain follows the error's absolute value, not its half-wave part | 4 of 6; closer on 2 | self-tuning's power doubles: 11.7 to 24.6 µW in scenario 1 (paper 11.0), 10.2 to 21.4 in scenario 2 (17.9) |
| G5: the gain starts at 10 or 40, not 0 | 3 of 6; closer on 1 | only the power moves, by 0.5 to 2.1 µW |
| G6: a simpler integration step (Euler) for the gain | none of 6 | |
| G7: the controller's error in µV, not relative to the target | all 6; closer on none | error up by 20 to 27 points, power down by 6 to 8 µW |
| G8: the controller acts every 100 ms, not every 20 | 10 of 20; closer on 2 | error up by 2 to 6 points where it moves |
| G9: the current ignores the electrode's impedance, in scenario 3 | all 6; closer on 4 | errors fall: self-tuning 44.9 to 19.9%, P10 62.3 to 33.9%, P40 42.9 to 16.4% (paper 6.5, 23.0, 4.0). Powers rise to 45.3, 24.6 and 52.2 µW (11.2, 6.2, 27.7) |
| G10: a high drive of about 26 spikes/s by our count (0.2357 nA) | all 20; closer on 2 | every error up, by 2 to 18 points |
| G11: 6 s more at low drive before scenario 2 starts | none of 6 | |
| the limit in scenario 3 on the delivered current, not on the controller's output | not scored by the rule | errors 25.6, 61.4 and 25.4%, powers 33.4, 7.4 and 31.4 µW (self-tuning, P10, P40) |

We ran G4 to G11 on 4 seeds first. At that size, two runs with the same settings already differ by more than one sd on
4 of the 20 numbers, which is why we went to 16. The rule's answer changed for G4 and G11.

### Two more settings

Same rule, same 16 seeds, each written down before it ran. In both, 16 control runs repeat the earlier ones bit for bit.

**No 3 mA limit** (`limit_variants.json`). Closer on 6 of the 8 numbers that matter, but it overshoots most powers. In
scenarios 1 and 2 the errors don't change. The twin was checked against the original only up to 3 mA, so
this goes beyond what we know it gets right. These runs were part of a larger batch. The file holds only their settings, so
it's for running them again, and the scorer won't accept the batch we stored with it.

| Scenario, controller | Error %, paper | 3 mA limit | No limit | Power µW, paper | 3 mA limit | No limit |
| --- | --- | --- | --- | --- | --- | --- |
| 1, self-tuning | 7.9 | 17.9 | 18.0 | 11.0 | 11.7 | 28.1 |
| 1, P26 | 18.9 | 24.9 | 25.6 | 28.2 | 17.7 | 35.5 |
| 2, self-tuning | 8.6 | 28.9 | 29.4 | 17.9 | 10.2 | 18.2 |
| 2, P40 | 5.0 | 28.0 | 28.9 | 34.8 | 19.5 | 40.7 |
| 3, self-tuning | 6.5 | 44.9 | 25.9 | 11.2 | 13.0 | 46.1 |
| 3, P40 | 4.0 | 42.9 | 25.8 | 27.7 | 14.3 | 49.3 |

**Fixed gains that multiply the error** (`p_law_variants.json`). We read the fixed gains as gain x beta. In the
circuit's own paper, the proportional controller multiplies the normalized error instead. Seven of eight numbers
matter, and it's closer on one of them, so we kept our reading.

| Scenario, controller | Error %, paper | Gain x beta | Gain x error | Power µW, paper | Gain x beta | Gain x error |
| --- | --- | --- | --- | --- | --- | --- |
| 1, P7 | 20.6 | 51.3 | 30.2 | 6.9 | 6.2 | 8.6 |
| 1, P26 | 18.9 | 24.9 | 28.1 | 28.2 | 17.7 | 10.1 |
| 2, P10 | 26.6 | 40.1 | 41.7 | 6.6 | 5.9 | 9.4 |
| 2, P40 | 5.0 | 28.0 | 40.7 | 34.8 | 19.5 | 11.0 |

### Seen afterwards

We looked these up in the stored runs after scoring them, so they're observations, not tests.

- **When self-tuning is off.** The paper says it turned off from 0 to 10 s and from 100 to 130 s in scenario 1. Ours gives
  no stimulation at all in the first stretch, on every seed. In the second it fades out, averaging 0.88 mA. With
  the absolute error (G4) it averages 1.96 and 2.48 mA.
- **How often P40 is at the limit.** In scenario 2 our P40 is at 3 mA 31% of the time, and uses 19.4 µW.
