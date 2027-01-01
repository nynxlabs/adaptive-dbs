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
| [Biswas & An 2024: gap tests](#one-setting-at-a-time) | the same question for the Biswas & An controllers | being checked | `biswas2024.py` |
| [Biswas & An 2024: drive and climb](#beta-drive-and-speed-of-the-climb) | how the beta drive and the speed of the controller's climb act together | being checked | `biswas2024.py` |
| [Biswas & An 2024: bursts](#beta-in-bursts) | what changes when beta comes in bursts | being checked | `biswas2024.py`, `biswas2024_bursts.py` |
| [Clinical rules](clinical-rules.md) | do two rules tested in people remove more beta than constant stimulation of the same power? (a third rule was run and isn't published yet) | being checked | `clinical_rules.py`, `clinical_rules_queue.sh`, `clinical_rules_follow.sh`, `clinical_rules_replay.sh` |
| [Clinical rules with bursts](clinical-rules.md#beta-in-bursts) | the same, while beta comes in bursts, and against each rule's own amplitudes played blind | being checked | `clinical_bursts.py`, `clinical_bursts_queue.sh`, `clinical_band.py` |
| [Clinical rules with a slow change](clinical-rules.md#beta-that-changes-slowly) | the same, while the drive switches every 30 s; the answer depends on which beta is counted | being checked | `clinical_slow.py`, `clinical_slow_queue.sh`, `clinical_band.py` |
| [Siddique et al. 2026](../../../../controllers/parkinsons/siddique2026/README.md#where-it-stands) | the paper's comparison of four controllers, with a constant drive and with bursts | being checked | `siddique2026.py` |
| [Burst timing](burst-timing.md) | when beta comes in bursts, do pulses that follow them on time remove more beta than late ones, a constant or a blind rhythm of the same power? the answer depends on the peak and on which beta is counted | being checked | `predictive_timing.py`, `predictive_timing_low.py`, `timing_lfp.py`, and two checks on the original model |
| [An on-off controller at low power](onoff-low-power.md) | can a simple controller find the bursts by itself, and beat a constant and a blind rhythm of the same power? | being checked | `onoff_low_power.py`, `onoff_low_power_queue.sh` |
| [A controller that allows for its own effect](onoff-own-effect.md) | does it help the on-off controller to keep in mind what it has just been giving? | being checked | `onoff_own_effect.py`, `onoff_own_effect_queue.sh` |
| [Varying beta](varying-beta.md) | what do controllers with fixed settings do when the beta level changes during a run? (one more controller was run and isn't shown yet) | being checked | `varying_beta.py`, `../parity/varying_beta_gpu.sh`, `../parity/varying_beta_90s_gpu.sh`, and a check on the original model |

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

## Biswas & An 2024

The controllers and their scores on the original circuit are on [their own page](../../../../controllers/parkinsons/biswas2024/README.md#where-it-stands).
Here we change our settings on the GPU version to see which ones matter. All of it uses seeds 0–15, 30 s each, at `f64+cableds`.
**Nothing here was adopted.** With our usual settings the GPU version passes its check against the original on all 19 numbers, but we haven't
checked it with the changed ones.

Unless we say so, the dual controller's current ramps down and the climbs have a steady speed. In the paper's figures the dual's
current drops to zero and the climbs get faster, so these tests don't show what our circuit would give with either of those.

The rule is the same as in the self-tuning [gap tests](#gap-tests): a change *matters* if it moves the mean by more than the sd over the seeds, and it's
*closer* if the new mean is nearer the printed value, as a ratio. We chose these tests after seeing our scores
on the original circuit, and wrote each set down before it ran.

### One setting at a time

| What we changed | Power, on-off (paper 81) | Power, dual (44) | Error, on-off (11) | Error, dual (30) | Efficiency, constant (1.8) | Efficiency, on-off (6.5) | Efficiency, dual (8.57) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nothing | 98.2 | 49.1 | 5.2 | 7.7 | 1.08 | 1.03 | 3.5 |
| the dual's current drops to zero | | 13.9 | | 65.3 | | | 26.4 |
| tau_m in milliseconds (the current jumps to its limit) | 144.0 | 74.1 | 0.4 | 23.8 | | 0.05 | 2.8 |
| tau_m in control periods (1 mA a step) | 143.8 | 68.7 | 0.5 | 28.9 | | 0.05 | 3.1 |
| Eq. (2) gives the current itself | 14.8 | 14.4 | 60.3 | 62.3 | | 25.0 | 26.1 |
| the current starts at 2.5 mA | 114.9 | 55.7 | 0.4 | 2.8 | | 0.51 | 2.7 |
| a weaker beta drive, 0.240 nA | 97.3 | 45.4 | 4.3 | 7.2 | 1.12 | 1.07 | 4.0 |
| weaker still, 0.235 nA | 95.1 | 40.8 | 5.1 | 10.7 | 1.34 | 1.31 | 5.4 |
| weaker still, 0.230 nA | 83.3 | 34.0 | 7.1 | 23.8 | 1.82 | 2.30 | 9.2 |

Power is in % of constant stimulation, the error in % of no stimulation, and the efficiency in %/µW. An empty cell doesn't change. The beta drive and
the speed of the climb both bring the on-off power down toward 81%, so we crossed them next.

### Beta drive and speed of the climb

Five weaker drives with four climbs each (`biswas2024_grid.json`), then our usual drive with slower climbs (`biswas2024_ramps.json`; the last row is from
the gap tests). Means, with the sd over the seeds in brackets. A star marks a number within one sd of the printed one. At 0.245 nA, 1 mA/s is our usual setting.

| Drive, nA | Beta without stimulation, µV | Climb, mA/s | Power, on-off (81) | Power, dual (44) | Error, on-off (11) | Error, dual (30) | Efficiency, constant (1.8) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.225 | 0.08 | 1 | 64.7 (6.6) | 2.5 (4.0) | 38.0 (16.7) | 125.9 (43.9) | 3.50 |
| 0.225 | 0.08 | 0.67 | 46.8 (6.6) | 0.4 (0.3) | 54.7 (18.5) | 105.2 (36.9) | 3.50 |
| 0.225 | 0.08 | 0.5 | 37.1 (5.0) | 0.2 (0.2) | 84.3 (31.8) | 114.1 (39.4) | 3.50 |
| 0.225 | 0.08 | 0.33 | 23.2 (3.1) | 0.1 (0.1) | 85.7 (17.1) | 103.6 (37.9) | 3.50 |
| 0.2275 | 0.08 | 1 | 73.2 (7.4) | 8.9 (9.8) | 32.8 (15.6) | 113.2 (47.6) | 3.33 |
| 0.2275 | 0.08 | 0.67 | 58.0 (5.3) | 5.0 (8.2) | 41.6 (12.4) | 108.8 (40.4) | 3.33 |
| 0.2275 | 0.08 | 0.5 | 46.2 (5.0) | 0.8 (0.5) | 57.8 (19.6) | 106.2 (41.1) | 3.33 |
| 0.2275 | 0.08 | 0.33 | 29.6 (3.8) | 1.9 (4.0) | 69.9 (20.1) | 106.4 (43.2) | 3.33 |
| 0.23 | 0.14 | 1 | 83.3 (7.5)\* | 34.0 (1.9) | 7.1 (1.7) | 23.8 (5.2) | 1.82\* |
| 0.23 | 0.14 | 0.67 | 73.1 (5.8) | 32.5 (2.5) | 11.1 (3.2)\* | 24.9 (3.3) | 1.82\* |
| 0.23 | 0.14 | 0.5 | 62.0 (5.4) | 30.2 (2.2) | 14.1 (3.4)\* | 28.3 (7.5)\* | 1.82\* |
| 0.23 | 0.14 | 0.33 | 46.9 (3.3) | 27.5 (2.0) | 20.3 (4.1) | 32.5 (4.7)\* | 1.82\* |
| 0.2325 | 0.16 | 1 | 90.3 (3.3) | 37.5 (2.0) | 5.4 (1.7) | 14.8 (2.5) | 1.56 |
| 0.2325 | 0.16 | 0.67 | 76.4 (3.8) | 35.7 (2.0) | 7.5 (1.5) | 16.9 (1.9) | 1.56 |
| 0.2325 | 0.16 | 0.5 | 68.6 (4.0) | 34.6 (1.7) | 11.0 (2.1)\* | 17.6 (3.0) | 1.56 |
| 0.2325 | 0.16 | 0.33 | 52.8 (4.2) | 30.7 (1.2) | 16.1 (2.3) | 23.5 (2.9) | 1.56 |
| 0.235 | 0.19 | 1 | 95.1 (4.7) | 40.8 (2.4) | 5.1 (1.7) | 10.7 (2.2) | 1.34 |
| 0.235 | 0.19 | 0.67 | 82.1 (6.1)\* | 38.5 (1.8) | 7.7 (2.1) | 12.9 (2.4) | 1.34 |
| 0.235 | 0.19 | 0.5 | 74.4 (5.1) | 37.2 (1.9) | 9.6 (2.2)\* | 13.9 (2.2) | 1.34 |
| 0.235 | 0.19 | 0.33 | 57.6 (4.7) | 34.3 (1.8) | 13.5 (2.0) | 18.2 (1.8) | 1.34 |
| 0.245 | 0.24 | 1 | 98.2 (4.0) | 49.1 (3.0) | 5.2 (0.9) | 7.7 (1.3) | 1.08 |
| 0.245 | 0.24 | 0.67 | 90.0 (2.8) | 47.0 (2.9) | 6.6 (1.3) | 8.7 (1.0) | 1.08 |
| 0.245 | 0.24 | 0.5 | 82.4 (3.4)\* | 43.7 (2.3)\* | 8.5 (1.7) | 10.7 (1.8) | 1.08 |
| 0.245 | 0.24 | 0.2 | 49.6 | 35.7 | 21.1 | 21.6 | 1.08 |

- **No setting we tried has all four within one sd yet.** The most is two: both errors at 0.23 nA and 0.5 mA/s, and both powers at
  0.245 nA and 0.5 mA/s. In the second, the dual's error is 10.7% and its efficiency 4.2 %/µW.
- **A slower climb lowers both powers, and so does a weaker drive.** Both mostly raise the errors.
- **Below 0.23 nA beta starts under the target,** so the dual controller hardly stimulates.
- **If the dual's current drops to zero,** it uses 0 to 14% of the power in each of the 22 settings where we ran it
  (all but the 0.67 and 0.5 mA/s rows at 0.245 nA).

The settings we had already run came out the same, number for number.

### Beta in bursts

The circuit's own code comes with ten burst signals, which switch the drive between 0.245 and 0.225 nA. We played them as they are, one for each
seed in turn (`biswas2024_bursts.json`, scored by `biswas2024_bursts.py`). We didn't find in the paper how beta varied, so bursts are our guess. The last column has a constant
drive with nearly the same mean beta.

| | Paper | Constant, 0.245 nA | Bursts | Constant, 0.235 nA |
| --- | --- | --- | --- | --- |
| Beta without stimulation, µV | | 0.24 | 0.18 | 0.19 |
| Power, on-off | 81 | 98.2 (4.0) | 93.9 (5.6) | 95.1 (4.7) |
| Power, dual | 44 | 49.1 (3.0) | 40.3 (2.6) | 40.8 (2.4) |
| Error, constant | 0.13 | 0.61 (0.53) | 0.88 (0.57) | 0.87 |
| Error, on-off | 11 | 5.2 (0.9) | 5.8 (1.9) | 5.1 (1.7) |
| Error, dual | 30 | 7.7 (1.3) | 13.4 (3.2) | 10.7 (2.2) |
| Efficiency, constant | 1.8 | 1.08 (0.04) | 1.78 (0.13) | 1.34 |
| Efficiency, on-off | 6.5 | 1.03 (0.10) | 1.72 (0.30) | 1.31 |
| Efficiency, dual | 8.57 | 3.5 (0.2) | 7.4 (0.6) | 5.4 |

We set out to compare seven of these, all but beta and the error with constant stimulation. Six matter, and all six come closer. The error with constant stimulation moves away.
Bursts also lower the mean beta, and that alone gives about the same powers. What the bursts add is efficiency and a larger error for the
dual controller. We haven't run bursts together with a slower climb, or with a dual controller that drops to zero.
