# controllers/parkinsons/brontestewart2020

> **in progress. a difference here may well be ours, not the paper's.**

The dual-threshold rule from Bronte-Stewart and co-authors, "Perspective: Evolution of Control Variables and Policies for Closed-Loop Deep
Brain Stimulation for Parkinson's Disease Using Bidirectional Deep-Brain-Computer Interfaces" (2020, Front Hum Neurosci 14:353, CC BY 4.0,
[doi](https://doi.org/10.3389/fnhum.2020.00353)), on the shared interfaces (`adapters/`). Above the upper threshold the amplitude goes up,
below the lower one it goes down, and in between it stays.

**This is a port, not a replication.** The rule was tested in people. On a simulated circuit there's no number in the paper to match, so a
result here says nothing about whether it helps patients.

`dual_threshold` builds the shared `DualThreshold` from beta at two amplitudes:

- **Vmin** is the lowest amplitude that helps enough, and beta there is the upper threshold.
- **Vmax** is the highest one without side effects. The lower threshold is halfway between beta at Vmin and beta at Vmax.
- **Ramps:** 0.25 mA per second up and 0.125 down, where Petrucci et al. 2021 ([doi](https://doi.org/10.1109/NER49283.2021.9441336)) started.
  Most of their participants ended lower.

**State: runs.** We ran it once on the Fleming 2020 circuit: [our study and its scores](../../../extras/fleming2020/twin/studies/clinical-rules.md).

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| how beta is smoothed | Little et al. 2013's 400 ms average. We read beta amplitude, where the paper reads beta power |
| the starting amplitude | Vmin. It can be set |
| the time between updates | the circuit's own, a required argument |

We read Petrucci et al. 2021 for facts only, as the author manuscript in PubMed Central. Nothing here copies its text, figures or tables.

Tests: `tests/test_clinical_rules.py`, on made-up signals.
