# plants/parkinsons/holt2014

> **in progress. a difference here may well be ours, not the paper's.**

A small loop between the STN and the GPe, with one average activity for each. Each side is described by how it responds to a short pulse in the
other: two damped waves that start after a delay. Joined together, they show which rhythms the loop makes stronger, healthy or parkinsonian.
From Holt & Netoff (2014), "Origins and suppression of oscillations in a computational model of Parkinson's disease"
(J Comput Neurosci 37:505, [doi](https://doi.org/10.1007/s10827-014-0523-7)).

**State: being checked.** Everything here is written in our own words and code, from facts in the authors' manuscript on
[PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC4225169/), and this is how far we got. We haven't looked for or opened any code for it.

**This is one part of the paper.** The paper fits the loop to a network of 500 spiking cells from another paper, Hahn & McIntyre (2010), and uses that
network for its results on stimulation. That half isn't here: no network, no stimulation and no controller. We have
[some parts of the network](../hahn2010/README.md).

## Scores so far

We wrote ten checks down before the run, from numbers and statements in the text and captions. None comes from reading a plot. How close is close
enough was our choice. **5 of 10 pass.**

| | Paper | Ours | |
| --- | --- | --- | --- |
| strongest rhythm, parkinsonian | 33 to 34 Hz | 28.0 Hz | missed |
| strongest rhythm, healthy | 28 to 30 Hz | 21.8 Hz | missed |
| its strength, healthy against parkinsonian | about half | 1.10 times | missed |
| both loops settle down after a push | yes | yes | passed |
| the parkinsonian loop rings for longer | yes | yes | passed |
| the parkinsonian loop rings faster | yes | yes, 38.7 against 22.9 Hz | passed |
| a longer delay in the loop slows the rhythm | to 30 Hz | 37.6 Hz with 3 ms more, 37.8 Hz with 2 ms more | missed |
| and changes its strength little | yes | 1.05 times | passed |
| a stronger GPe response makes the rhythm stronger | yes | 0.99 times | missed |
| and changes its frequency little | yes | by 0.2 Hz | passed |

- **Three of the passes say little.** Our parkinsonian loop makes two rhythms stronger, near 28 and 38 Hz. With a longer delay the second one
  becomes the strongest, so that pass compares two different rhythms. The two passes on ringing compare the one near 38 Hz with the healthy
  loop's one near 23 Hz, and those may not be the same rhythm either.
- **With one change of ours, 7 of 10 pass.** The strongest rhythms are then at 33.1 Hz and 28.5 Hz, and a stronger GPe response makes the rhythm
  1.13 times as strong. The healthy rhythm is still the stronger one, by 1.17 times, the healthy loop then rings very slightly longer, and a longer delay
  gives 31.6 Hz. That change isn't in the code here.
- **We're still looking for why** the healthy rhythm isn't weaker in ours. It missed in all four versions we planned, which scored 5, 7, 5 and 4 of 10.

The runs are from December 25, 2026, in double precision. Nothing in them is random, so there are no seeds. To repeat them (under a second):

```bash
uv run python -c "
from plants.parkinsons.holt2014.panel import features
print(*features({'gain_factor': 1.1}).items(), sep='\n')"
```

## Try it

```python
import numpy as np
from plants.parkinsons.holt2014 import HEALTHY, PD, build_loop

noise = np.random.default_rng(0).standard_normal(10_000)   # 10 s, one value per ms
for name, state in (("healthy", HEALTHY), ("parkinsonian", PD)):
    loop = build_loop(state)
    hz, gain = loop.resonance()
    print(f"{name}: strongest at {hz:.1f} Hz, gain {gain:.2f}, output varies by {loop.respond(noise).std():.3f}")
```

`build_loop` takes `gpe_gain` (a stronger or weaker GPe response), and `extra_delay` and `stn_extra_delay` (a later start for either response, in
samples). The result gives the loop's poles, its gain at any frequency, and its output for any input.

It doesn't have the shared `Plant` interface, so controllers can't run on it. We didn't find where or how strongly a pulse would act on this loop,
and we don't want to make that up.

## What we chose ourselves

| | Ours |
| --- | --- |
| length of one sample | 1 ms |
| `gamma` | the factor a wave shrinks by each sample, counted from the wave's own start |
| a cosine wave's transform | `(1 - gamma cos(omega) / z) / (1 - 2 gamma cos(omega) / z + gamma² / z²)`, our change |
| delays | whole samples after the pulse |
| how the loop closes | `STN / (1 + GPe × STN)`, with the STN's waves starting downward |
| the strongest rhythm | the highest peak between 0 and 100 Hz, in steps of 0.01 Hz |
| a longer delay | only the GPe's response starts later. We ran 3 and 2 ms, and scored the one that lands nearer 30 Hz |
| a stronger GPe response | 10% stronger |

## Files

| File | Holds |
| --- | --- |
| `params.py` | the fitted waves, healthy and parkinsonian |
| `loop.py` | the two responses, the closed loop, and what it does with an input |
| `panel.py` | the numbers our checks read |

Tests: `test_holt2014.py` here. They check the code (each wave, and the loop against a step-by-step calculation), not the paper's results.

## Patents

Two patents from the paper's lab describe stimulation methods. [US 9,352,155](https://patents.google.com/patent/US9352155) (Moehlis, Wilson & Netoff)
describes computing a stimulus from neurons' phase response curve with a Lyapunov exponent. [US 10,071,248](https://patents.google.com/patent/US10071248)
(Netoff, Wilson, Moehlis & Holt Becker) describes using the slope of such a curve, measured with electrodes, to set when to stimulate. Those methods
aren't in our code for this paper.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the methods in a device or on people, check the patents first.
