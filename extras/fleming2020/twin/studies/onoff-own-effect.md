# Does it help a controller to allow for its own effect on beta?

> **in progress. a difference here may well be ours, not the paper's.**

**This is our own study, not a replication of a paper.** It runs on the GPU version of the Fleming 2020 circuit, with a controller of ours. There's no paper to match, and nothing here says what would happen in patients.

[Our first on-off controller](onoff-low-power.md) lost the bursts, and it looked like its own pulses were the reason: they lower the beta it reads. So this one keeps in mind what it has just been giving. The same beta reading
means "burst" when stimulation has been on, and "gap" when it hasn't.

**Everything here is GPU only, at about a fifth of the power of a constant 2.5 mA, and on the circuit's own 21–29 Hz reading.** We haven't read these runs over 13–35 Hz, because they didn't keep their LFP. In
[the burst-timing study](burst-timing.md#over-a-wider-band) the wider band made a big difference.

## The controller

- **An estimate:** every 20 ms, the log-odds that the circuit's drive is high. It's a fixed weighted sum of 47 terms: the last ten beta readings, the last ten amplitudes, their squares, and products of the two. They
  reach back about 0.2 s. The beta reading is the first controller's.
- **A switch:** 1.5 mA above one level of the estimate, 0 below another, with shortest on and off times and ramps of 12 mA/s.
- **The weights were fitted once, before tuning,** on 230 finished runs of the first study, by logistic regression. **The true burst times were the labels.** We only know them because we make the bursts. In a patient the
  labels would have to come from somewhere else. While it runs, the controller never gets a burst time.
- **Setting it:** ten new seeds (560–569), sixteen versions and three blind rhythms, and the script picked one of each. The picked controller switches on above 1.34 and off below 0.34 (log-odds), and stays on for at least
  0.5 s and off for at least 0.2 s.
- **Scoring it:** 40 new seeds (580–619) with new bursts, 20 s each. The constant and the rhythm get this controller's power on every seed.

**The rule** is the first study's: a win needs 3 points or more of beta suppression over both the constant and the best blind rhythm, with both 95% intervals above 0. It's a loss if 3 points can be ruled out against
either. Anything else is unclear. We expected about 2 points, so an unclear answer or a loss, and kept the 3 anyway: a rhythm needs no sensor, so a controller should beat it by a margin that matters.

## The answer: unclear

| | Beta suppression, % | Power, % of 2.5 mA |
| --- | --- | --- |
| pulses told the burst times (comparison) | 40.3 [39.4, 41.2] | 19.7 |
| **this controller** | **29.5 [28.5, 30.5]** | 18.9 |
| its amplitudes played on another seed | 28.2 [27.0, 29.5] | 18.9 |
| the first controller (comparison) | 27.9 [26.8, 29.0] | 19.2 |
| best blind rhythm, 1.5 mA every 0.6 s | 27.8 [26.4, 29.2] | 18.9 |
| constant, about 1.1 mA | 14.0 [12.3, 15.8] | 18.9 |

| Difference, points | |
| --- | --- |
| this controller − constant | +15.4 [13.6, 17.3] |
| this controller − best blind rhythm | **+1.7 [0.35, 3.05]** |
| this controller − its own amplitudes on another seed | +1.3 [−0.01, 2.55] |
| this controller − the first one | +1.5 [0.5, 2.6] |
| told pulses − this controller | +10.8 [9.8, 11.8] |

- **It removed a little more beta than the blind rhythm, but less than the 3 points we'd asked for.** The interval just reaches 3, so the rule says "unclear". That's neither a win nor nearly one.
- It beat the constant clearly, but its amplitudes played on another seed do nearly as well. So most of that gain comes from pulsing, not from following beta. Against those amplitudes, its interval reaches 0.
- It did better than the first controller, by 1.5 points, with slightly less power. That doesn't prove the reason we gave for the first one's loss, because the switch settings changed too.
- **The estimate is only somewhat better than the reading alone.** It tells whether the drive is high at that moment at 0.69 [0.68, 0.70], against 0.64. 0.5 is a coin toss and 1 is perfect. If we allow for both being about 60 ms late, as on
  [the first controller's page](onoff-low-power.md#why-as-far-as-we-can-tell), it's 0.75 against 0.67. We looked at that after scoring.

Both controllers leave about 10 points to the pulses that are told the burst times. Beta read during stimulation didn't show them the way well enough here. We stopped at two, as the plan said.

## Limits

- The weights come from the same circuit and the same kind of bursts as the test, with the true burst times as labels. That's close to the best case for an estimate like this.
- Two controllers of one family were tried. Others may do better.
- One network, bursts switched from outside, and every gap lasts 0.3 s.
- The LFP has no stimulation artifact and no recording noise.
- The other seed's amplitudes match the power only on average, not on each seed.

## Running it

```bash
bash twin/studies/onoff_own_effect_queue.sh    # from extras/fleming2020: tuning and both scored runs, about 3 GPU-hours (RTX 3070)
```

Then `onoff_own_effect.py score`. The fitted weights are in `onoff_own_effect_fit.json`, and `fit --raw` makes that file from the first study's runs. We tidied the code before publishing it. Then we scored the saved runs again
with it, and every number on this page came out the same.

## Patents

- **Switching on beta:** the application [US 2025/0194986](https://patents.google.com/patent/US20250194986A1) (Newronika) describes acting when beta reaches a threshold measured off medication. This controller
  switches on an estimate made from beta and its own amplitudes.
- **The estimate:** the application [US 2023/0191130](https://patents.google.com/patent/US20230191130A1) (Purdue University) describes reading neural activity, determining a statistical model from it, and stimulating
  based on that model.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
