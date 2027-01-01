# Popovych, Lysyansky, Rosenblum, Pikovsky & Tass 2017: smooth feedback, and four kinds of pulses

> **in progress. a difference here may well be ours, not the paper's.**

**Status: being checked.** We've scored the network without stimulation, and [6 of 9 checks pass](#where-it-stands). By a rule we wrote
before that run, we stopped there until we understand the weak network. The runs the paper is mostly about, with stimulation, haven't been
done, so nothing here says how well its controllers work.

The paper turns smooth delayed feedback into pulses that real DBS could give, and asks which pulses still pull STN cells out of step. We
wrote this from the paper and its supplement only (Popovych, Lysyansky, Rosenblum, Pikovsky & Tass 2017, PLOS ONE 12:e0173363, CC BY 4.0),
and haven't looked for or opened any code for it. It isn't [the other 2017 paper](../popovych2017/README.md), on a pause inside each
pulse, but both use the same two networks.

The equations and the whole cell table are the ones of [popovych2019](../popovych2019/README.md), and a test holds our copy of this paper's table to it.
This folder adds what differs:

- `params.py`: two couplings, `STRONG` (GPe to STN 1.7 nS/um2, period 110 ms) and `WEAK` (1.28, 100 ms), and our time steps
- `controlled.py`: `Popovych2017PulsatilePlant`, the shared `Plant` interface, with the four pulse types, the smooth current and the noise
- [`adapters/popovych2017pulsatile_panels.py`](../../../adapters/popovych2017pulsatile_panels.py): the paper's conditions

Its controllers are one class: [controllers/parkinsons/popovych2017pulsatile](../../../controllers/parkinsons/popovych2017pulsatile/README.md).

```bash
uv run pytest -q plants/parkinsons/popovych2017pulsatile tests/test_nonlinear_delayed_feedback.py tests/test_popovych2017pulsatile_networks.py
```

## Where it stands

Nine checks on the network without stimulation, written down with their limits before the run. Seven compare with numbers printed in the
text, none with a plot. The limits are ours. R says how closely the STN cells burst together: 1 is all at once, near 0 is no order. Each
value is the mean over three networks, read from 50 to 200 s, after 300 s to settle.

| Check | Paper | Ours | |
| --- | --- | --- | --- |
| strong: mean R, within 0.05 | about 0.69 | 0.71 (0.69, 0.69, 0.75) | passes |
| weak: mean R, within 0.05 | about 0.21 | 0.148 (0.164, 0.124, 0.156) | **fails** |
| strong, with noise: mean R, within 0.05 | about 0.66 | 0.609 (0.681, 0.591, 0.555) | **fails**, by 0.001 |
| strong: LFP period, within 3 ms | about 110 ms | 110.3 ms | passes |
| weak: LFP period, within 3 ms | about 100 ms | 100.7 ms | passes |
| strong: spread (SD) of the raw LFP, within 0.002 | about 0.02 | 0.0246 | **fails** |
| strong: mean size of the filtered LFP, within 0.002 | about 0.018 | 0.0187 | passes |
| strong: time in which at least 95% of the cells have a burst phase, at least 95% | our own check | 99.9% | passes |
| weak: the same | our own check | 99.9% | passes |
| **Passed** | | | **6 of 9** |

**Read with that:**

- **The strong networks were picked** because no wave travels round their ring, by [the 2019 rule](../popovych2019/README.md#the-wave-free-networks).
  One search serves both 2017 papers: it kept 401, 404 and 405 and left out 402 and 403
  ([the list](../popovych2019/wave-free-strong.json)). Without a wave R is higher, so the first check gets easier to pass. The noisy runs use the
  same three. The weak ones are 401 to 403 as they come.
- **The two 2017 papers don't confirm each other here.** Our runs for both start from the same saved networks.
- **We don't know yet why our weak network is calmer.** We looked for a mistake of ours and haven't found one.
  [The other page](../popovych2017/README.md#where-it-stands) says what we tried.
- **With noise, our three networks differ a lot,** so that miss is small beside their spread. We read the noise's strength, 0.06, as mV per
  √ms, and another reading would change it.

**Not run yet:** smooth feedback at the paper's settings and over K, the share of delays that work, the four pulse types, and the feedback that tunes
itself.

To repeat the run (about 4 hours of CPU time with the networks' 300 s; `RL_DBS_WORKERS` sets how many runs go at once):

```bash
RL_DBS_WORKERS=3 uv run python -c "
from adapters import popovych2017pulsatile_panels as p
if __name__ == '__main__':
    config = dict(spinup_s=300.0, t_stim_s=20.0, t_from_s=50.0, t_end_s=200.0, min_silence_ms=30.0, other_silences_ms=[25.0, 40.0],
                  networks=3, networks_files=dict(strong='wave-free-strong.json'),
                  conditions=[dict(name='strong', coupling='strong', law='none'), dict(name='weak', coupling='weak', law='none'),
                              dict(name='noisy', coupling='strong', law='none', noise=0.06)])
    t = p.conditions(config, seed=401)['features']
    print(*zip(t['x'], t['y']), sep='\n')"
```

## As a plant

- `amplitude` is the paper's feedback signal in pA/um2, positive or negative.
- `waveform="smooth"`: the current itself, held for one plant step of 4/13 ms.
- `waveform="A"` to `"D"`: one charge-balanced pulse per plant step (1/130 s), a short phase and one ten times longer. A and D start with the
  short phase, B and C with the long one. The amplitude goes to the short phase in A and B and to the long one in C and D, so at the
  same amplitude A and B carry a tenth of the charge.
- `noise`: white noise on every cell's membrane potential. The paper uses 0.06.
- Signals, at 13 kHz: `stn_lfp_filtered` (the paper's x) and `stn_lfp`.

## What we couldn't find in the paper, and what we chose

| Open | Ours |
| --- | --- |
| integration method and step | fixed-step RK4 at 1/52 ms, or 1/65 ms for 0.2 ms pulses and while the network settles |
| starting state | as on [the 2019 page](../popovych2019/README.md#what-we-couldnt-find-in-the-paper-and-what-we-chose): random voltages, then 300 s without stimulation or noise |
| run length, averaging window and number of networks | 50 to 200 s and three networks without stimulation; with it, the last 20 s of 100 s |
| what counts as a spike and a burst | an upward crossing of 0 mV; a burst starts after 30 ms of silence. 25 and 40 ms give the same R |
| the noise's unit, and how it's added | mV/√ms, constant over each step |
| the unit of time in the self-tuning feedback | ms |

## You could help by

- telling us where one of these settings is given, if we missed it
- running the weak network with your own solver, and comparing its R with ours
