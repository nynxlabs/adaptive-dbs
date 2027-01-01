# controllers/parkinsons/little2013

> **in progress. a difference here may well be ours, not the paper's.**

The on/off rule of Little and co-authors, "Adaptive deep brain stimulation in advanced Parkinson disease" (2013, Ann Neurol 74:449,
[doi](https://doi.org/10.1002/ana.23951)), on the shared interfaces (`adapters/`): stimulate while beta is above one threshold, with ramps
at both ends.

**This is a port, not a replication.** The rule was tested in people. On a simulated circuit there's no number in the paper to match, so a
result here says nothing about whether it helps patients.

| Piece | Does |
| --- | --- |
| `RampedThreshold` | the shared `SingleThreshold` with a delay after the crossing and a straight ramp up and down |
| `Bilateral`, `shared_band` | one rule per side, and one filter for both (Little et al. 2016, [doi](https://doi.org/10.1136/jnnp-2015-310972)). Our circuits have one side, so these are only tested on made-up signals |

**State: runs.** We ran it once on the Fleming 2020 circuit: [our study and its scores](../../../extras/fleming2020/twin/studies/clinical-rules.md).

## From the papers

- **The beta it reads:** the recording filtered around the person's beta peak, rectified, and averaged over the last 400 ms. ±3 Hz around the
  peak is from Little et al. 2016 and Tinkhauser et al. 2017, for most of their participants.
- **The threshold:** set so stimulation is on about half the time. On average that was 3.9% above the mean beta.
- **Ramps and delay:** 250 ms up and 250 ms down, 30 to 40 ms from the crossing to stimulation.

[`adapters/clinical_lfp.py`](../../../adapters/clinical_lfp.py) computes that beta from a recording.
[`adapters/beta_bursts.py`](../../../adapters/beta_bursts.py) counts beta bursts the way Tinkhauser et al. 2017 do; they used this same rule.

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| the filter's type and order | Butterworth, second order |
| what happens when beta crosses back during a ramp | the ramp turns round where it is |
| whether the delay also applies when stimulation ends | it does |

We read the 2013 paper for facts only. Nothing here copies its text, figures or tables.

Tests: `tests/test_clinical_rules.py`, on made-up signals.
