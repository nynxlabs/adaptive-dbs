# Popovych, Lysyansky & Tass 2017: a pause inside each pulse

> **in progress. a difference here may well be ours, not the paper's.**

**Status: being checked.** We've scored the network without stimulation, [below](#where-it-stands). The runs the paper is mostly
about, with stimulation, are on hold: none has been run, so nothing here says how well its controllers work.

The paper sends feedback pulses to STN cells that burst together, and asks whether a pause between the two halves of each pulse helps
pull them apart. We wrote this from the paper and its supplement only (Popovych, Lysyansky & Tass 2017, Sci Rep 7:1033, CC BY 4.0), and
haven't looked for or opened any code for it.

The equations, wiring and cells are the ones of [popovych2019](../popovych2019/README.md), checked against this paper's own text and
Table S1. So this folder only holds what differs:

| Set | GPe to STN strength | LFP period in the filter | The paper's network |
| --- | --- | --- | --- |
| `SYNCHRONIZED` | 1.7 nS/um2 | 110 ms | bursts together |
| `WEAK` | 1.28 nS/um2 | 100 ms | bursts together weakly, on and off |

```python
from plants.parkinsons.popovych2017 import SYNCHRONIZED
from plants.parkinsons.popovych2019 import PlantConfig, Popovych2019Plant, PulseShape

plant = Popovych2019Plant(PlantConfig(network=SYNCHRONIZED, pulse=PulseShape(gap_ms=5.0)), seed=0)
```

Its controllers are one class: [controllers/parkinsons/popovych2017](../../../controllers/parkinsons/popovych2017/README.md).
[`adapters/popovych2017_panels.py`](../../../adapters/popovych2017_panels.py) runs the paper's conditions.

```bash
uv run pytest -q plants/parkinsons/popovych2017 tests/test_scheduled_feedback.py tests/test_popovych2017_panels.py tests/test_wave_free.py
```

## Where it stands

Five checks on the two networks without stimulation, written down with their limits before the run. Four compare with numbers printed in
the text, none with a plot. The limits are ours. R says how closely the STN cells burst together: 1 is all at once, near 0 is no order.
Each value is the mean over three networks, read from 50 to 300 s (synchronized) or 50 to 400 s (weak), after 300 s to settle.

| Check | Paper | Ours | |
| --- | --- | --- | --- |
| synchronized: mean R, within 0.05 | about 0.69 | 0.70 (0.70, 0.68, 0.73) | passes |
| synchronized: LFP period, within 3.3 ms | about 110 ms | 110.3 ms | passes |
| weak: mean R, within 0.05 | about 0.19 | 0.155 (0.156, 0.161, 0.148) | passes |
| weak: LFP period, within 3 ms | about 100 ms | 100.6 ms | passes |
| synchronized: time in which at least 95% of the cells have a burst phase, at least 95% | our own check | 99.96% | passes |
| **Passed** | | | **5 of 5** |

**Read with that:**

- **The synchronized networks were picked.** As on the 2019 page, a random start can settle into a wave that travels round the ring, so
  we use the first three networks without one, by [the same rule](../popovych2019/README.md#the-wave-free-networks), fixed before this run. It kept
  401, 404 and 405 and left out 402 and 403
  ([the list](../popovych2019/wave-free-synchronized.json); 406 to 408 were already running and aren't counted). Without a wave R
  is higher, so the first check gets easier to pass. It says nothing about starts with a wave.
- **The weak networks weren't picked**, because the paper calls that network only weakly synchronized, so
  there's no steady state to look for. They are 401, 402 and 403 as they come. Waves come and go in them: one was there in 91% of the seconds we read.
- **Our weak network is calmer than the paper's, and we don't know why yet.** It passes, but it's low. Eight more networks (701 to 708, 300 s each)
  gave 0.148. Halving our time step didn't raise it, and neither did working out R with separate code. Waves don't explain it either:
  R is about the same in the seconds without one. This network sits close to a steep change, so a small difference in our numerics could still matter.
  Our planned checks of feedback on this network allow only 0.03, so this gap alone could fail them.
- **The period checks say little.** Short trial runs had already shown about 111 and 101 ms.

**Not run yet:** feedback on the weak network at four pauses, the paper's main examples, and how R changes as the feedback gets stronger.

To repeat the run (about 5 hours of CPU time with the networks' 300 s; `RL_DBS_WORKERS` sets how many runs go at once):

```bash
RL_DBS_WORKERS=3 uv run python -c "
from adapters import popovych2017_panels as p
if __name__ == '__main__':
    off = dict(signal='constant', K=0.0, t_from_s=50.0)
    config = dict(spinup_s=300.0, t_stim_s=20.0, min_silence_ms=30.0, other_silences_ms=[25.0, 40.0], networks=3,
                  networks_files=dict(SYNCHRONIZED='wave-free-synchronized.json'),
                  conditions=[dict(off, name='sync', network='SYNCHRONIZED', t_end_s=300.0),
                              dict(off, name='weak', network='WEAK', t_end_s=400.0)])
    t = p.conditions(config, seed=401)['features']
    print(*zip(t['x'], t['y']), sep='\n')"
```

## What we couldn't find in the paper, and what we chose

The solver, the starting state, and what counts as a spike and a burst are as on
[the 2019 page](../popovych2019/README.md#what-we-couldnt-find-in-the-paper-and-what-we-chose). Bursts read with 25 or 40 ms of silence give the same R
here too. The rest:

| Open | Ours |
| --- | --- |
| how many networks stand behind a value | three, one run each |
| how long the averages are | as above without stimulation. With it: 170 to 320 s for the main examples, 90 to 240 s for steady pulses, 50 to 400 s for the weak network |
| how K goes up when the state carries on | in steps held for 100 s, each read over its last 70 s |
| which K the power laws are fitted over | 10 to 100 for linear feedback; 10^5 to 10^8 or 10^7 to 10^8 for nonlinear |

## You could help by

- telling us where one of these settings is given, if we missed it
- running the weak network with your own solver, and comparing its R with ours
