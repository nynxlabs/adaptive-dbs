# Clinical rules on the twin

> **in progress. a difference here may well be ours, not the paper's.**

**This is our own study, not a replication of a paper.** We took rules for adaptive DBS that were tested in people and ran them on the GPU
version of the Fleming 2020 circuit. None of these papers used this circuit, so there's nothing to match, and nothing here says how the
rules do in patients.

**The comparison isn't complete.** We ran three rules. Two are here:

- **Single threshold** ([Little et al. 2013](../../../../controllers/parkinsons/little2013/README.md)): on above one beta level, off below it, between 0 and 2.5 mA.
- **Dual threshold** ([Bronte-Stewart et al. 2020](../../../../controllers/parkinsons/brontestewart2020/README.md)): up above one level, down below
  another, still in between, from 1.1 to 3.0 mA.

The third rule isn't published yet: not its code, not its scores. So please don't read this page as a ranking of the clinical rules. Intervals
that correct for the number of rules are 98.3% ones, because they count all three.

## The question

Does a rule remove more beta than **constant stimulation of the same power**? If not, only the amount of stimulation matters here, not when it
comes. Unless it says otherwise, beta is the circuit's own reading, 21–29 Hz. Suppression is the percentage below the same seed without DBS, and a
difference is in points of that percentage.

## Steady beta

The circuit's drive is constant here, so beta is steadily high. That's the easy case for constant stimulation. 16 seeds (420–435), 45 s each, scored from 15 s to 45 s,
in `f64+cableds`. The plan was written before the runs; the two follow-ups below were planned after the first scores.

**Setting the rules,** on 8 other seeds: the beta peak is at 26 Hz. The single threshold is the level that was on closest to half the time
(0.95 times the mean beta, 49.6%). The dual threshold's levels are beta at 1.1 mA, and halfway from there to beta at 3.0 mA.

| | Beta suppression % | Power, % of 2.5 mA | Same-power constant we ran | Rule minus that constant [95%] |
| --- | --- | --- | --- | --- |
| Single threshold | 20.0 | 19.0 | 1.1 mA | +0.1 [−0.8, 1.0] |
| Dual threshold | 41.6 | 29.9 | 1.37 mA | +1.5 [0.6, 2.4] |
| *Other settings* | | | | |
| Single threshold at the printed average level | 13.9 | 11.9 | none close | |
| Dual threshold, started at 3.0 mA | 42.4 | 30.3 | 1.37 mA | +2.3 [1.2, 3.4] |

| Constant, mA | 1.1 | 1.37 | 1.5 | 2.0 | 2.5 | 3.0 |
| --- | --- | --- | --- | --- | --- | --- |
| Beta suppression % | 19.9 | 40.1 | 61.5 | 71.8 | 76.3 | 98.9 |
| Power, % of 2.5 mA | 19.4 | 30.0 | 36.0 | 64.0 | 100 | 144 |

**No clear difference from the constant, for either rule at its main settings.** For the dual threshold that needs explaining:

- **First we read the constant off a curve** through the amplitudes we'd run. That gave −8.1 points [−9.9, −6.3] with a smooth curve and −6.1 [−7.7, −4.6]
  with straight lines, so a loss. For the single threshold it gave +0.1 [−1.3, 1.5] and −1.1 [−2.8, 0.6].
- **Then we ran 1.37 mA itself.** The curve had been about 10 points off there, because the circuit's response is steepest between 1.1 and 1.5 mA. The loss
  was gone.
- **The plan asked for two readings to agree** before calling a difference clear. The second one, at each seed's own power with 1.37 mA added to the curve, is +1.6 [−0.2, 3.4], which
  includes 0. So it isn't called clear, even though the one in the table is above 0.
- **Started at 3.0 mA instead,** both readings are above 0: +2.3 [1.2, 3.4] and +1.4 [0.3, 2.4]. We'd planned that version only as a side check, so we take it as a hint, not as the answer.
- At the printed average level, the single threshold's two curve readings disagree (+1.5 [0.7, 2.2] and −1.6 [−2.3, −0.9]), and we ran no constant beside it.

### Does following beta help?

We played each rule's amplitudes back on the next seed, where they have nothing to do with that seed's beta. Same amplitudes, same power on average, no feedback.

| | Rule | Played blind | What feedback adds [95%] | [98.3%] |
| --- | --- | --- | --- | --- |
| Single threshold | 20.0 | 20.3 | −0.3 [−2.2, 1.6] | [−2.7, 2.1] |
| Dual threshold | 41.6 | 41.4 | +0.2 [−1.3, 1.7] | [−1.7, 2.1] |

**No clear effect of feedback with steady beta.** It could still be up to about 2 points either way, so this isn't "feedback does nothing".

## Beta in bursts

Here the circuit's drive goes up and down, using the ten burst signals that come with the authors' model: bursts of 0.1 s or 0.6 to 1 s, with 0.3 s between them. Nothing is read off
a curve this time. On each seed, each rule meets two rivals with its own power: **a constant**, and **its own amplitudes from another seed, played blind**. 20 seeds (480–499), two
per burst signal, scored from 8 s to 30 s. The rules were set again, on bursting beta.

Written before the run: a rule is **better** if it's at least 3 points above both rivals and both 98.3% intervals are above 0, and **worse** if an interval is below 0 against either one.
Anything else is **unclear**.

| | Suppression %: rule | Constant | Played blind | Rule minus constant [98.3%] | Rule minus blind [98.3%] | Power, % of 2.5 mA | |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Single threshold | 24.3 | 29.9 | 21.8 | −5.6 [−10.0, −1.2] | +2.5 [−0.1, 5.1] | 26.4 | worse than the constant |
| Dual threshold | 41.5 | 41.5 | 41.6 | +0.0 [−2.4, 2.5] | −0.1 [−2.5, 2.2] | 32.5 | unclear |

- **Single threshold, as we set it:** its timing may have helped a little (+2.5), but that interval reaches 0. Played blind it lost 8.1 points to the constant [−13.2, −3.0], so here the switching
  between 0 and 2.5 mA is what costs, as far as this can tell.
- **Dual threshold:** it moves too slowly for bursts this short. Its amplitude strayed only about 0.05 mA around 1.42 mA, so it was nearly a constant itself. This hardly tests its feedback.

**Over a wider band (not planned, done after the result).** Between bursts the beta peak drops to about 18 Hz, which the circuit's reading misses. So we read the saved signals again over 13–35 Hz. That's also a
different filter from the circuit's, so the columns differ a little in method too: with this filter, the single threshold's loss to the constant over 21–29 Hz is −6.0 instead of −5.6. The answers stay the same:

| Rule minus | 21–29 Hz, circuit's reading | 13–35 Hz, unplanned |
| --- | --- | --- |
| Single threshold: constant | −5.6 [−10.0, −1.2] | −5.0 [−6.8, −3.3] |
| Single threshold: played blind | +2.5 [−0.1, 5.1] | +0.1 [−1.4, 1.6] |
| Dual threshold: constant | +0.0 [−2.4, 2.5] | +0.8 [−1.0, 2.5] |
| Dual threshold: played blind | −0.1 [−2.5, 2.2] | −0.1 [−2.0, 1.7] |

## Beta that changes slowly

Here the drive is high for 30 s and low for 30 s in turn, the schedule of Fleming, Orłowski, Lowery & Chaillet 2020, started at four points of its cycle. The rules keep the levels found at
steady beta. The rivals and the words better, worse and unclear are those of the burst study. 20 seeds (640–659), 90 s each, scored from 8 s.

**The answer depends on which beta is counted, so the two readings belong together:**

| | 21–29 Hz, circuit's reading (planned) | 13–35 Hz (**unplanned look**, after the result) |
| --- | --- | --- |
| Single threshold minus constant [98.3%] | +4.5 [2.9, 6.2] | **−2.7 [−4.4, −0.9]** |
| Single threshold minus played blind | +8.6 [7.7, 9.6] | +0.5 [−0.2, 1.3] |
| Dual threshold minus constant | +4.8 [3.8, 5.8] | **−1.3 [−2.4, −0.1]** |
| Dual threshold minus played blind | +7.8 [6.3, 9.3] | +2.1 [1.5, 2.6] |

- **The low drive mostly moves beta from about 26 Hz to about 20 Hz.** It hardly lowers it. Without DBS, beta in the high stretches is 3.2 times the low stretches' on the circuit's reading, but
  only 1.16 times over 13–35 Hz. Over 13–21 Hz it's the other way round: 2.6 times higher in the *low* stretches.
- **By the plan's rule both are better than both rivals on the circuit's reading.** They listen near 26 Hz, so they put their power where that reading is high. When beta moves to 20 Hz they take it for gone
  and hold back, while the constant goes on lowering it. That's why both fall behind the constant over the wider band.
- The columns also differ in method: the wider band uses our own filter on the saved signals. That filter over 21–29 Hz gives +6.0 [4.0, 8.0] and +6.9 [5.9, 8.0] against the constant, 1.5 to 2 points more
  than the circuit's reading, so the change of sign comes from the band, not the filter.
- So this doesn't show that beta fell and the rules followed it, and it isn't a result to quote without the second column.

On the circuit's reading:

| | Suppression %: rule | Constant | Played blind | Power, % of 2.5 mA: all, high stretches, low stretches |
| --- | --- | --- | --- | --- |
| Single threshold | 15.5 | 11.0 | 6.9 | 9.4, 18.8, 0.1 |
| Dual threshold | 28.3 | 23.6 | 20.5 | 24.5, 29.0, 20.0 |

**The single threshold's gain over the constant depends on where in the cycle a run starts:** +0.4, +10.5, +10.7 and −3.5 points for the four starts, and above 0 on 14 of the 20 seeds. Its interval holds for the average
of these four starts only. Its gain over playing blind, and both of the dual threshold's, are above 0 on all 20 seeds.

## Limits

- One network. The seeds only change its starting state, so the intervals cover less than they seem to. The 95% ones aren't corrected for
  looking at several rules.
- The lowest amplitude (1.1 mA) is ours: it's where beta starts to fall in this circuit, not a clinical benefit. The highest one (3.0 mA) is the circuit's limit.
- The two rules have different amplitude limits, so the numbers don't compare them with each other.
- The circuit has no side effects, so ramps and limits only cost something here.
- GPU only. We haven't repeated it on the original model.
- The circuit's striatal input stops 22 s into each run. With steady beta, neither rule's answer changes between the seconds before and after. With bursts, the single threshold's loss is about as big
  after as before (−5.8 and −5.4 points), but after it the interval reaches 0.
- We didn't vary the rules' amplitudes, so other settings may do better.
- The steady and bursting results aren't a clean comparison: the rules were set again, and the single threshold used more power with bursts. For the same reason, slowness alone doesn't explain why the
  slow and bursting results differ.
- The slow change is a model test: two levels, one hold time, three changes a run. It's much faster than medication, movement or sleep.

## Running it

```bash
bash twin/studies/clinical_rules_queue.sh     # from extras/fleming2020: set the rules, then the comparison
bash twin/studies/clinical_rules_follow.sh    # the 1.37 mA constant
bash twin/studies/clinical_rules_replay.sh    # the amplitudes played blind
bash twin/studies/clinical_bursts_queue.sh all     # bursts: a short check, then every step
bash twin/studies/clinical_slow_queue.sh all       # the slow change, the same way
```

`clinical_bursts.py score` and `clinical_slow.py score` then score those two, and `clinical_band.py` (`bursts` or `slow`) reads them over the wider band.

The comparisons themselves are in [`adapters/scenarios/clinical_rules.py`](../../../../adapters/scenarios/clinical_rules.py), which runs on any circuit that records an LFP
and takes an amplitude, and [`clinical_bursts.py`](../../../../adapters/scenarios/clinical_bursts.py) and [`clinical_slow.py`](../../../../adapters/scenarios/clinical_slow.py) beside it. This is the code of our runs with the third rule taken out. We scored the saved runs again with it, and every
number for these two rules and the constants came out the same.

## Patents

- **Bronte-Stewart et al.'s rule:** [US 10,864,368](https://patents.google.com/patent/US10864368) (Medtronic) describes keeping beta between two bounds, and how each one is set. Our upper
  threshold is set in a similar way, our lower one isn't.
- **Little et al.'s rule:** the application [US 2025/0194986](https://patents.google.com/patent/US20250194986A1) (Newronika) describes acting when
  beta reaches a threshold measured off medication. Ours is set so that stimulation is on about half the time.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
