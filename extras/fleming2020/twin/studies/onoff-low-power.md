# Can an on-off controller find the bursts by itself?

> **in progress. a difference here may well be ours, not the paper's.**

**This is our own study, not a replication of a paper.** It runs on the GPU version of the Fleming 2020 circuit. The controller is ours, and simple on purpose. There's no
paper to match, and nothing here says what would happen in patients.

In the [burst-timing study](burst-timing.md), 1.5 mA pulses that were *told* when each beta burst starts and stops removed more beta than a constant and than a blind rhythm of the same power.
A real controller isn't told. It has to read the bursts from beta, while its own pulses are changing that beta.

**Everything here is GPU only, at about a fifth of the power of a constant 2.5 mA, and on the circuit's own 21–29 Hz reading.** Over 13–35 Hz most of the told pulses' lead over the blind rhythm
[went away](burst-timing.md#over-a-wider-band). We haven't read these runs over that band, because they didn't keep their LFP.

## The question

Does the controller remove more beta than **both** a constant and the best blind rhythm of the same power?

**The rule,** written before the runs: a win needs 3 points or more over each, with both 95% intervals above 0. It's a loss if 3 points can be ruled out against either one. Anything else is unclear.
Beta suppression is the percentage below the same seed without DBS, and a difference is in points of it.

## The controller

Every 20 ms it filters the circuit's LFP at 21–29 Hz (past samples only), rectifies it and averages the last 40 ms. It switches on above one level and off below the same or a lower one, and it acts 20 ms later. The
amplitude is 0 or 1.5 mA, with ramps of 12 mA/s.

- **Setting it:** ten seeds (500–509) with the burst signals that come with the authors' code. Twelve versions of the controller and six blind rhythms, and the script picked one of each. The picked controller switches on and off at one level, 0.97 times the mean reading without DBS, and stays on for at
  least 0.3 s. The picked rhythm is 1.5 mA every 0.6 s. Faster ones (0.2 to 0.4 s) did no better.
- **Scoring it:** 40 new seeds (520–559), each with its own new bursts made by the same recipe, 20 s each. The constant and the rhythm get the controller's power on every seed.

## The answer: a loss, to the blind rhythm

| At 19.2% power | Beta suppression, % |
| --- | --- |
| pulses told the burst times (comparison) | 38.9 [37.9, 39.9] |
| best blind rhythm | 28.5 [27.4, 29.7] |
| **the controller** | **27.9 [27.0, 28.7]** |
| its amplitudes played on another seed | 26.9 [25.9, 27.9] |
| constant, about 1.1 mA | 15.0 [13.3, 16.7] |

| Difference, points | |
| --- | --- |
| controller − constant | +12.8 [11.1, 14.5] |
| controller − best blind rhythm | **−0.7 [−1.9, 0.6]** |
| controller − its own amplitudes on another seed | +0.9 [−0.2, 2.1] |
| told pulses − controller | +11.1 [10.1, 12.1] |

- **It can't be 3 points better than a rhythm that never looks at beta.** That doesn't make them equal: the interval runs from 1.9 points worse to 0.6 better.
- It does beat the constant, but so does the blind rhythm. Its amplitudes do nearly as well on another seed, where they have nothing to do with the bursts. So nearly all of its gain comes from pulsing, not from following beta.

### Why, as far as we can tell

We looked at this after scoring. It fits the runs, but no run tested it.

- **Its own pulses hide the burst.** How well does the reading tell a burst from a gap? 0.5 is a coin toss and 1 is perfect. Without DBS it's 0.86, with this controller running 0.69, and under the told pulses 0.52. (This allows for
  the reading being about 60 ms late.)
- So in a long burst it switches on, beta drops, it switches off, and beta comes back. It spent 57% of each long burst at 1 mA or more, and 55% of each gap. The told pulses: 90% and 7%.
- That made it a rhythm of its own, switching on about every 0.46 s.

## Limits

- One simple rule with twelve settings. Other controllers may do better. We tried [one that allows for its own effect](onoff-own-effect.md).
- One network. The bursts are switched from outside, by one recipe, and every gap lasts 0.3 s.
- **The LFP here has no stimulation artifact and no recording noise,** so this is an easy case for a controller that reads beta.
- We set the levels on seeds with the same average beta as the scored ones. In a person that drifts.
- The other seed's amplitudes match the power only on average, not on each seed.

## Running it

```bash
bash twin/studies/onoff_low_power_queue.sh    # from extras/fleming2020: tuning and both scored runs, about 3 GPU-hours (RTX 3070)
```

Then `onoff_low_power.py score`, and `look` for the section on why. We tidied the code before publishing it. Then we scored the saved runs again with it, and every number on this page came out the same.

## Patents

The application [US 2025/0194986](https://patents.google.com/patent/US20250194986A1) (Newronika) describes acting when beta reaches a threshold measured off medication. Our threshold is a multiple of the
circuit's mean beta reading without DBS.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
