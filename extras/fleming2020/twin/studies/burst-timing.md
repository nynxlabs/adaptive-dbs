# Does timing matter when beta comes in bursts?

> **in progress. a difference here may well be ours, not the paper's.**

**This is our own study, not a replication of a paper.** It runs on the Fleming 2020 circuit, mostly on its GPU version, with the ten burst signals that come with the
authors' code. The paper didn't ask this question, so there's nothing to match, and nothing here says what would happen in patients.

**No controller runs here.** We know when each burst starts and stops, because we switch the circuit's drive ourselves. So the pulses are
fixed in advance, and they show what good timing is worth at most with this on/off pattern. A real controller would have to find the bursts by itself.

## The question

When beta comes in bursts, does stimulation that follows them **on time** remove more beta than the same stimulation 0.2 s **late**, than a **constant** of the same power, and than a
**blind rhythm** of the same power that goes on and off without looking?

Beta suppression is the percentage below the same seed without DBS. A difference is in points of that percentage, with a 95% interval. Power is a percentage of a constant 2.5 mA.
Unless a table says otherwise, beta is the circuit's own reading, 21–29 Hz. **Which band is counted matters a lot here:** see [the wider band](#over-a-wider-band).

## The short answer

- **At a 2.5 mA peak (50% power): no.** On time beat late, but it removed 12.8 points less beta than a constant of the same power.
- **At a 1.5 mA peak (19% power): yes, on the circuit's reading.** On time beat the constant by 24.7 points and the best of ten blind rhythms by 10.3. More than half of the lead over the constant needs no timing.
  The lead over the blind rhythm also held in the original model.
- **Over 13–35 Hz most of that last lead is gone:** 2.2 points instead of 10.3.

## First run: two peaks

10 seeds (440–449), one burst signal each, 30 s, in `f64+cableds`. The amplitude goes to its peak at the first 20 ms step after the drive goes up, and to 0 after it goes down, at 12 mA/s. The plan said before the run that the
2.5 mA peak decides, and that 1.5 mA is a second look.

| Beta suppression, % | 2.5 mA peak, 50% power | 1.5 mA peak, 19% power |
| --- | --- | --- |
| on time | 46.2 [43.7, 48.8] | 39.3 [37.3, 41.3] |
| 0.2 s late | 38.4 [35.9, 41.0] | 33.0 [31.3, 34.7] |
| 0.2 s early | 51.8 [49.9, 53.7] | 38.0 [35.5, 40.5] |
| same bursts, wrong order | 37.5 [34.9, 40.1] | 27.8 [25.8, 29.9] |
| constant of the same power | 59.0 [55.1, 62.9] (1.69–1.86 mA) | 15.4 [12.5, 18.4] (1.06–1.15 mA) |

| Difference, points | 2.5 mA (decides) | 1.5 mA |
| --- | --- | --- |
| on time − late | +7.8 [5.6, 10.0] | +6.3 [3.8, 8.8] |
| on time − constant | **−12.8 [−14.6, −10.9]** | +23.9 [21.5, 26.3] |
| on time − wrong order | +8.7 [7.1, 10.4] | +11.5 [10.5, 12.4] |

**By the rule we'd written, the answer was "stop":** on time had to beat both the late pulses and the constant. That stays the answer at 2.5 mA.

A likely reason, which we haven't tested: this circuit answers little up to about 1.1 mA and strongly by 1.5 mA. At low power a constant sits below that step, while 1.5 mA pulses clear it. At higher power the constant is
already past it, and pauses only lose.

"Early" uses something no controller has, since the drive is switched from outside.

## Second run: low power, new seeds

The 1.5 mA lead was seen after the fact, so it got one test of its own: 20 new seeds (450–469), the same ten signals, and a harder rival. We first tried ten blind rhythms on the first run's seeds (periods of 0.6, 1.2 and 3 s, peaks of 1.4 to
1.85 mA) and kept the best one, 1.5 mA every 0.6 s. Every pattern has the same power on every seed. Two seeds share each burst signal, so we average
those two first, and the intervals are over the ten signals.

**The rule:** a win needs 3 points or more over the constant *and* over the blind rhythm, with both intervals above 0.

| At 19.2% power | Beta suppression, % |
| --- | --- |
| on time | 39.1 [38.0, 40.2] |
| 0.2 s late | 32.2 [30.2, 34.2] |
| best blind rhythm | 28.8 [26.4, 31.3] |
| constant, 1.06–1.15 mA | 14.4 [10.8, 18.0] |

| Difference, points | Whole | In bursts | In gaps |
| --- | --- | --- | --- |
| on time − constant | **+24.7 [21.1, 28.3]** | +30.6 | +2.5 |
| on time − blind | **+10.3 [7.9, 12.6]** | +14.0 | −4.1 |
| late − blind | +3.4 [1.5, 5.2] | +3.8 | +1.9 |
| blind − constant | +14.4 [11.7, 17.2] | +16.5 | +6.6 |

**That's a win by the rule.** Two things go with it. The blind rhythm alone gets 14.4 of the 24.7 points, so most of the lead over the constant comes from pulsing, not from timing. And 0.6 s was the shortest period we tried, so a
faster rhythm might do better. (We later tried 0.2 to 0.4 s in [another study](onoff-low-power.md), and they did no better.)

## In the original model

The same amplitudes, call by call, on the authors' own NEURON model. Six seeds in two steps, each with its rule written first.

| On time − blind, points | Seeds | Mean [95%] |
| --- | --- | --- |
| First check: 2 seeds | 5.9, 9.3 | 7.6 |
| Second: 4 new seeds | 11.4, 15.9, 10.5, 11.2 | **12.3 [8.2, 16.4]** |
| All six, the first two included | | 10.7 [7.4, 14.1] |
| GPU version, 20 seeds | | 10.3 |

- **The lead over the blind rhythm holds there**, and we see no clear difference from the GPU version (+2.0 [−2.5, 6.5]).
- On time minus the constant, over the first 12 s: 21.4 and 24.6 points, against 25.3 on the GPU version.
- The intervals use the GPU version's spread between seeds, because four seeds can't tell their own well.
- We didn't run the late pulses, the 2.5 mA peak or the other rhythms there.

## Over a wider band

Between bursts this circuit's beta peak drops from about 26 to about 18 Hz, which its own reading misses. So we ran the low-power batch again, kept the LFP this time, and read it over 13–35 Hz. **This wasn't planned before we saw the win,** but its rule was
written before the rerun. Every stored reading came back exactly.

| Difference, points | Circuit's reading | 21–29 Hz, our filter | 13–35 Hz | 13–35 Hz in bursts | 13–35 Hz in gaps |
| --- | --- | --- | --- | --- | --- |
| on time − constant | +24.7 [21.1, 28.3] | +24.4 [20.8, 28.1] | **+12.5 [9.7, 15.4]** | +23.3 | −10.5 |
| on time − blind | +10.3 [7.9, 12.6] | +8.1 [5.8, 10.4] | **+2.2 [0.9, 3.6]** | +10.0 | −14.4 |
| on time − late | +6.9 [5.0, 8.8] | +4.6 [2.8, 6.5] | **+0.7 [−0.7, 2.0]** | +7.4 | −13.9 |

- **By the same rule the answer over 13–35 Hz is "unclear":** the lead over the blind rhythm is above 0, but under 3 points, and the interval doesn't rule 3 out.
- Following the bursts helps inside them in both bands. It costs in the gaps, where the pulses are off and beta goes on near 18 Hz.
- The blind rhythm was picked on the circuit's reading. Another one may do better over 13–35 Hz.
- GPU version only. The runs on the original model didn't keep their LFP.

**So a lead from this page should name its band, and the two numbers against the blind rhythm belong together: 10.3 and 2.2.**

## Limits

- The pulses are told when bursts start and stop. Nothing here shows that a controller would get these leads. [The one we tried](onoff-low-power.md) didn't beat the blind rhythm.
- One network, ten burst signals, gaps always 0.3 s. The intervals cover other starting states, not other circuits or people.
- Two peaks, one ramp speed. The answer changed with the peak, so it may change with other settings.
- The circuit has no side effects, and its striatal input stops 22 s into each run. On time against late, the constant and the blind rhythm comes out on the same side before and after.
- The intervals aren't corrected for looking at several differences.

## Running it

```bash
bash twin/studies/predictive_timing_queue.sh smoke   # from extras/fleming2020: a 0.4 s check, then
bash twin/studies/predictive_timing_queue.sh full    # the first run, about 1.2 GPU-hours (RTX 3070)
bash twin/studies/predictive_timing_low_queue.sh     # the rhythms and the second run, about 2 GPU-hours
bash predictive_timing_neuron_queue.sh               # the original model: 2 seeds, then 4 more
bash predictive_timing_neuron_size_queue.sh          # about 27 CPU-hours for the 4
```

`predictive_timing.py score`, `predictive_timing_low.py score`, and `judge` in the two NEURON modules then score them. `timing_lfp.py` (`run`, `verify`, `score`) keeps the LFP and reads the wider band. Despite the file names, nothing in this study predicts beta:
they come from the question that started it, whether a controller that predicts beta would have anything to win here.

We tidied the code before publishing it. Then we scored the saved runs again with it, and every number on this page came out the same.
