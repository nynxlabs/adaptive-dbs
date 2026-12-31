# controllers/essential_tremor/tian2024

> **in progress. a difference here may well be ours, not the paper's.**

The controller of Tian, Saradhi, Bello, Johnson, D'Eleuterio, Popovic & Lankarany, "Model-based closed-loop control of thalamic deep
brain stimulation" (2024, Front Netw Physiol 4:1356653, CC BY 4.0, [doi](https://doi.org/10.3389/fnetp.2024.1356653)).
`FrequencyPID` compares the strength of the muscle signal with a target every 20 seconds, and turns the DBS frequency up or down: a
proportional–integral–derivative (PID) controller, Eq. 10.

**State: being checked.** We test the controller on [a table of the paper's own outputs](../../../plants/essential_tremor/tian2024_table/README.md),
not on a brain model. The paper's full model goes from the thalamus to the muscle. We haven't built it: we didn't find in the paper the synapses that turn
DBS pulses into input to the thalamus. Everything here comes from the paper and its supplement, and we haven't opened the authors' code.

## Scores so far

The paper's supplement lists the DBS frequency at 5, 10, 15 and 20 minutes, for five targets (its Table 4) and five values of the proportional gain
Kp (its Table 5): 40 numbers. We count a match when ours is within 3 Hz. We set that limit ourselves, before the run: the case that's in
both tables differs by up to 2.8 Hz between them.

**17 of 40 match so far.** Each cell is ours / the paper's, in Hz, and bold is a match.

| Case | 5 min | 10 min | 15 min | 20 min |
| --- | --- | --- | --- | --- |
| target 1, 2.85e-4 mV² | 128.3 / 137.2 | 143.2 / 148.8 | 148.3 / 151.8 | **149.6 / 152.0** |
| target 2, 3.11e-4 mV² | **123.1 / 126.0** | 131.9 / 135.0 | 135.1 / 141.7 | 137.1 / 143.0 |
| target 3, 3.21e-4 mV² | 121.1 / 125.5 | **129.1 / 127.1** | **129.9 / 127.1** | **130.0 / 128.4** |
| target 4, 3.63e-4 mV² | 113.1 / 120.4 | **119.6 / 119.4** | **120.0 / 117.1** | **120.0 / 118.8** |
| target 5, 4.14e-4 mV² | 102.9 / 114.7 | 109.6 / 116.1 | 110.0 / 114.9 | 110.0 / 113.8 |
| Kp 100 | 121.2 / 200.0 | 129.1 / 187.2 | 129.9 / 167.9 | 130.0 / 149.4 |
| Kp 1,000 (the same case as target 3) | **121.1 / 122.7** | **129.1 / 127.7** | **129.9 / 129.4** | **130.0 / 130.2** |
| Kp 10,000 | **120.4 / 121.0** | 128.9 / 125.3 | 129.9 / 126.6 | **130.0 / 128.0** |
| Kp 50,000 | 117.0 / 127.3 | **127.9 / 126.1** | **129.7 / 129.7** | 129.9 / 126.7 |
| Kp 100,000 | 117.2 / 124.2 | 126.8 / 121.6 | 129.3 / 123.6 | **129.8 / 127.2** |

The Kp rows use target 3. The five targets are printed in the legend of the paper's Fig. 8B. AI agents
read them there twice, and a person hasn't checked them yet.

**We're still looking for why the rest differ.** Our 5-minute values are lower than the paper's in every row. The largest gaps are at Kp 100, where
ours settles near 130 Hz, and the paper's is at 200 Hz after 5 minutes and comes down from there. Three things we chose ourselves could matter:

- **No noise.** Our table gives the same output at every step. The paper seems to work the output out again each time, with new noise. We
  haven't tried that.
- **The starting frequency.** We start at 10 Hz. Starting at 50 Hz gives 16 matches, and at 130 or 200 Hz 15.
- **The error sum at a limit.** Ours keeps growing. Pausing it gives the same 40 numbers.

To look for slips of our own, we wrote the controller a second time from the paper's text alone, without looking at the first one. It gives the same
40 numbers. It can't catch a misreading that both versions share.

**The run:** December 25, 2026, in double precision. Nothing in it is random, so there's one run per setting, and it takes a second:

```python
from adapters.tian2024_panels import pid_table

out = pid_table({"u0": 10, "error_sum": "keep"}, seed=0)["features"]   # u0: the starting frequency; "hold" pauses the error sum
print(dict(zip(out["x"], out["y"])))
```

## What we didn't find, and chose ourselves

| Not found | Ours |
| --- | --- |
| the first frequency | 10 Hz, the bottom of the paper's range |
| the error before the first step | none, so the first derivative is 0 |
| what the error sum does while the frequency sits at 10 or 200 Hz | keeps growing, as Eq. 10 is written |
| the output between the table's 14 frequencies, and its noise | straight lines, no noise |

`u0` and `error_sum` are required arguments, with no defaults. Tests: `tests/test_tian2024_pid.py`, on made-up values, not the paper's results.
