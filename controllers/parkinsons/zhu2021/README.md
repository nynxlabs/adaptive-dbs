# controllers/parkinsons/zhu2021

> **in progress. a difference here may well be ours, not the paper's.**

The controllers of Zhu, Wang, Li, Liu & Grill, "Adaptive Parameter Modulation of Deep Brain Stimulation Based on Improved Supervisory
Algorithm" (2021, Front Neurosci 15:750806, CC BY 4.0, [doi](https://doi.org/10.3389/fnins.2021.750806)), on the shared
interfaces (`adapters/`). Each reads beta power after every pulse and sets the DBS frequency, between 5 and 200 Hz.

| Controller | Does |
| --- | --- |
| `PositionalPI` | proportional (P) or proportional–integral (PI) control (Eq. 10) |
| `RBFSupervisor` | the same, beside a small neural network that learns while it runs, and takes over from it (a radial-basis-function network, Eq. 11–19) |

**State: built, not compared with the paper yet.** We've tested them on made-up plants only. They haven't run on the paper's circuit, which
is [Kumaravelu et al. 2016](../../../plants/parkinsons/kumaravelu2016/README.md). Two things have to happen first:

- a person checks our readings of that circuit's figures;
- the circuit gives what these controllers need. The paper stimulates the GPi, and reads beta from the average voltage of its cells. Our version
  of the circuit stimulates the STN, and reads beta from GPi spikes, once every 0.1 s. Until then, the adapter
  refuses to pair them.

Everything here comes from the paper. We haven't opened the authors' code.

## What we didn't find, or could read more than one way

| Open | Ours |
| --- | --- |
| how beta power in dB is computed | left to the circuit, so the target has to be on the circuit's own scale |
| what the integral sums | `integral_in`: seconds in our comparison; milliseconds or updates are the other options |
| how the target is scaled before it enters the network | `input_offset` and `input_scale`: (target − 120) / 50 in our comparison |
| the network's hidden nodes | five, with the paper's printed centers and widths |
| the momentum term | `momentum`: the difference of the last two values |
| the order of one learning step | output first, then all three updates from the same old values |

**The direction is our own choice too:** we take the error as beta minus target, so beta above the target raises the frequency.

We found no limit on the integral or on the network's output, so ours have none. While the frequency sits at 200 Hz and beta stays above the target, both keep growing, and take
time to come back down.

What's in `code type` is a required argument, with no default. The network's settings are partly ours, so its first results will test our
choices as much as the paper's method.

- The timing is shared with [Su et al. 2019](../su2019/README.md), and so are `adapters/scenarios/su2019.py` and
  `adapters/su2019_panels.py`, which score and run both papers' comparisons.
- Tests: `tests/test_su2019_zhu2021.py`, on made-up plants.
