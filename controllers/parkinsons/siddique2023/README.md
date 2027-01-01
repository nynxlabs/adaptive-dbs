# controllers/parkinsons/siddique2023

> **in progress. a difference here may well be ours, not the paper's.**

**Parts of a detector, not one you can run yet.** They come from Siddique, Zhang & An, "Monitoring time domain characteristics of Parkinson's
disease using 3D memristive neuromorphic system" (2023, Front Comput Neurosci 17:1274575, CC BY 4.0,
[doi](https://doi.org/10.3389/fncom.2023.1274575)). The paper trains neural networks to tell, from when the cells of the STN fire, whether
a simulated brain is healthy or parkinsonian, and works out what they'd cost on a chip. The spikes come from the circuit of
[Kumaravelu et al. 2016](../../../plants/parkinsons/kumaravelu2016/README.md), 1,000 samples per state, over 2.5 s each. It doesn't stimulate. An adaptive controller
could use a detector like it to decide when to.

**State: built, parts only.** Nothing has been trained or compared with the paper yet, so there are no scores. We worked from the
paper alone, and this is how far we got.

## What's here

All of it is in `parts.py`.

| Part | From | What you can use it for |
| --- | --- | --- |
| `bounded_relu`: an activation that sharpens, step by step, into a spike | Eq. 2 | training a network of ordinary units and ending with one that spikes |
| `add_timing_noise`, `NOISE_MS`: shifts every spike time by a random amount, at three strengths | Eqs. 3 and 4, Algorithm 1 | testing how any reader of spike times copes with noise |
| `LAYERS`: the sizes of the three networks | Fig. 5 | building networks of the same shape |
| `TRAINING`, `SPLITS`, `split_sizes`: the optimizer, its learning rate, the epochs, and how the samples are split | section 3.2 | the same |
| `Confusion`: nine scores for a yes-or-no detector, from its four counts | the measures of Table 1, with their standard formulas | scoring anything that says "parkinsonian" or "not", on any circuit |

## What's missing

| We didn't find | What it's needed for |
| --- | --- |
| the spike times themselves, or the settings and seeds the circuit ran with. The paper says its data are available on request | training and testing |
| how a list of spike times becomes the network's input: its length, padding and scale | the first layer |
| how the 137 outputs become two classes, and which parts of the LSTM layer spike | the network |
| the loss, the batch size, the starting weights, and when and how fast the activation sharpens | training |
| the trained weights, and the rest of the chip simulator's settings | the cost on a chip |

**Next:** with the samples from the authors, or our own from our version of that circuit, and our own choices for the rest, a detector of this shape
could be trained. It would be our version of it, and we'd say so.

## Our choices

- **`add_timing_noise` doesn't clip or re-sort** the times it shifts, and leaves zeros alone, as Algorithm 1 does.
- **The noise is in ms,** like the spike times. We didn't find its unit.
- **`Confusion` counts Parkinson's as the positive class,** and raises an error when a score is undefined.

Tests: `tests/test_siddique2023.py`. They check the code, not the paper's results.
