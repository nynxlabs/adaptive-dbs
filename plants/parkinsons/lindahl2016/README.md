# Lindahl & Hellgren Kotaleski 2016: a basal ganglia network that loses its dopamine

> **in progress. a difference here may well be ours, not the paper's.**

**Status: being checked.** Going off the paper, this is how far we got: 2 of 2 checks on single cells, 22 of 28 on the whole network, 6 of 10 on
what holds the striatum back, and 6 of 9 on choosing between two actions ([scores](#how-far-we-got)). Our intact network never
chose an action, so read that last score as "not really tested". A second set of runs [hasn't been run](#what-hasnt-been-run).

80,000 spiking cells in seven groups: three in the striatum (D1, D2 and fast-spiking cells, FSN), two in the GPe (TA and TI), the STN and the
SNr. About 54 million synapses connect them, some of which weaken or strengthen with use. Twenty settings change when dopamine is lost. We wrote it from
Lindahl & Hellgren Kotaleski (2016), "Untangling Basal Ganglia Network Dynamics and Function", eNeuro 3(6):ENEURO.0156-16.2016
([doi](https://doi.org/10.1523/ENEURO.0156-16.2016), CC BY 4.0), and haven't opened the authors' code.

| File | Holds |
| --- | --- |
| `params.py` | Tables 1 to 9, one condition (`NetworkParams`) and our numerics |
| `model.py` | `Network`: Eq. 1 to 6 compiled with numba, the wiring, and `isolated_cell_rate` |
| `controlled.py` | `Lindahl2016Plant`, the shared `Plant` interface |
| `analysis.py` | the paper's measures: Fano factor (Eq. 7), oscillation index (Eq. 8), coherence, phase relation, CV |

[`adapters/lindahl2016_panels.py`](../../../adapters/lindahl2016_panels.py) runs the paper's conditions. At full size, one simulated second
takes up to 50 s on one CPU thread of a busy machine; at a tenth of the size, about 3 s.

```bash
uv run pytest -q plants/parkinsons/lindahl2016 tests/test_lindahl2016_panels.py
```

## Try it

```python
from adapters.interface import StimCommand
from plants.parkinsons.lindahl2016 import Lindahl2016Plant, NetworkParams, PlantConfig

plant = Lindahl2016Plant(PlantConfig(network=NetworkParams(dop=0.0, scale=0.02)), seed=0)   # no dopamine, a fiftieth of the cells
off = plant.step(1.0, StimCommand())
on = plant.step(1.0, StimCommand(on=True, amplitude=100.0))                                 # 100 pA into every STN cell
print(off.observation.mean("stn_rate"), on.observation.mean("stn_rate"))
```

- **Stimulation.** The paper has no pulses. Its stimulation is a constant current into every cell of one nucleus, so `amplitude` is that
  current in pA (positive excites), with `on`, and there's no frequency or pulse width. The nucleus is the STN unless
  `PlantConfig(target=...)` says otherwise. We didn't find the size of the current in the paper; the range, 1000 pA either way, is ours.
- **Signals**, at 1 kHz: the mean firing rate of each group (`d1_rate`, `d2_rate`, `fsn_rate`, `ta_rate`, `ti_rate`, `snr_rate`,
  `stn_rate`). The model has no LFP. `plant.spikes()` gives every spike. A step is a whole number of milliseconds.
- **Conditions.** `NetworkParams(dop=0.8)` is the control network, and `dop=0.0` the one without dopamine, which is the plant's default.
  `state="slow"` is the cortical slow wave. `restore`, `g_scale`, `fan_in`, `tau`, `ext_delay` and `silent` are the changes the paper
  tries. `scale` shrinks every group and keeps the contacts per cell.

## How far we got

The checks come from the paper's text and tables, none from a value read off a plot. We wrote them, their limits and the seeds down before
the scored runs. Most ask only for a direction, because that's what the text gives. Limits without a number in
the text are ours, such as 15%, 1.5 to 2.5 times and 4 of 7 groups. Network values are means over three networks (seeds 501 to 503), and each check was judged once.

**Single cells: 2 of 2.** Without synaptic input, the paper's TA cell fires at 8 Hz and its TI cell at 18 Hz. Ours fire at 8.1 and 18.3
(limit: within 15%). The TA cell can also stay silent for ever, so we start it above its threshold.

**The whole network: 22 of 28.** 80,000 cells, with and without dopamine, for 20 s in cortical activation and 80 s in the slow wave.

| What we looked for | Limit | Ours | |
| --- | --- | --- | --- |
| D1 cells, with dopamine | 0.01 to 2 Hz | 1.2 | holds |
| D2 cells, with dopamine | 0.01 to 2 Hz | 1.98 | holds, just |
| fast-spiking cells, with dopamine | 10 to 20 Hz | 38.9 | **misses** |
| SNr cells, with dopamine | 20 to 35 Hz | 44.1 | **misses** |
| the STN fires about 100% faster without dopamine | 1.5 to 2.5 times | 3.3 times (6.1 to 20.5 Hz) | **misses** |
| GPe cells fire less regularly (higher CV) without dopamine, activation and slow wave | both above 1 times | 1.19 and 1.69 times | both hold |
| without dopamine, TI cells fire slower than TA cells, activation | below 1 times | 0.93 times | holds |
| the same, TI cells have a lower CV, activation | below 1 times | 4.8 times | **misses** |
| the same, TI cells have a higher CV, slow wave | above 1 times | 0.84 times | **misses** |
| with dopamine, no kind of cell pair is coherent, activation | below the significance level | highest 0.45 times the level | holds |
| the same, slow wave | below the significance level | highest 2.4 times the level (STN pairs) | **misses** |
| without dopamine, every kind of pair is coherent, activation and slow wave | above the significance level | lowest 1.5 and 3.0 times the level | both hold |
| without dopamine, which groups fire in phase and which out of phase: six kinds of pair, activation and slow wave | within a quarter cycle, or outside it | as the paper says | all 12 hold |
| more synchrony without dopamine | 4 of 7 groups | 7 of 7 | holds |
| more oscillation without dopamine | 4 of 7 groups | 5 of 7 | holds |

**What holds the striatum back: 6 of 10.** The paper says that inhibition from fast-spiking and TA cells matters more when the
cortex drives the striatum weakly, and inhibition among the striatum's own output cells (D1 and D2) when it drives it strongly. The
numbers are how much each source alone lowers the rate, in Hz, in a network of about 3,000 D1 and D2 cells.

| Cells, cortical drive | From D1 and D2 cells | From fast-spiking cells | From TA cells | Checks |
| --- | --- | --- | --- | --- |
| D1, 0.8 times | 1.04 | 0.94 | 0.30 | **both miss** |
| D2, 0.8 times | 0.86 | 0.59 | 0.41 | **both miss** |
| D1, 1.5 times | 27.7 | 2.4 | 2.5 | both hold |
| D2, 1.5 times | 18.9 | 1.2 | 3.3 | both hold |

The other two checks hold: the share that comes from D1 and D2 cells grows with the drive, in both.

**Choosing between two actions: 6 of 9.** A quarter of the cells. Two groups of striatal cells, one per action, get a burst of extra input, and an
action counts as chosen when its SNr cells fall below half their normal rate. "Contrast" is how often only the action with the
stronger input is chosen, over all unequal pairs of inputs.

| What we looked for | Ours | |
| --- | --- | --- |
| the direct pathway alone chooses between unequal inputs | in 50% of trials | holds |
| alone, it chooses both actions at two strong inputs, in more than half of the trials | 88% | holds |
| adding the indirect pathway makes choosing both rarer | 8.8% to 0%, over all inputs | holds, but it proves nothing (below) |
| without inhibition among D1 and D2 cells, choosing both at two strong inputs is more common | 0% and 0% | **misses** |
| the same without inhibition from fast-spiking cells | 0% and 0% | **misses** |
| without dopamine, contrast is worse | 0% with, 0.6% without | **misses** |
| without dopamine, the SNr fires faster | by 1.7 Hz | holds |
| restoring the cortex's input to D1 cells brings contrast back | 0.6% to 15% | holds |
| restoring the cortex's input to D2 cells brings contrast back | 0.6% to 1.9% | holds, barely |

How to read them:

- **Our intact network, with dopamine, both pathways and all its inhibition, never chose anything**, in any trial. So four of these checks had no working choice to compare with:
  the two without inhibition, the one without dopamine, and the one on the indirect pathway, which holds only because nothing is chosen at all.
- **Taking out the inhibition among D1 and D2 cells makes it choose**: the stronger input then wins alone in 55% of trials with unequal inputs,
  and in 1.7% without inhibition from fast-spiking cells. We had no check for that.
- **It's a near miss.** With the strongest unequal inputs, the winner's SNr cells fall from 44 to 25.7 Hz, and they'd have to
  go below 22. The rate of each trial is in the saved runs, as `snr_hz`.
- **One of our choices matters here.** We mix the cells of the two actions, cell by cell. In a small trial afterwards, in the second simulator below (one network,
  four trials per pair), giving each action its own half of the striatum was enough to choose, but only at the strongest unequal pair, and a third layout did
  worse. We changed nothing because of it.
- **The fast-spiking rate isn't a blind test.** One of [our choices](#what-we-chose) was made after short trials had shown these cells firing too fast, and it
  more than halved their rate. It still misses. Those trials had also shown that the SNr and STN checks might miss.
- **The STN check depends on the cortical state.** We didn't find which one the 100% is for, and chose activation before the run. In the slow wave,
  ours goes up 2.2 times, from 6.7 to 14.5 Hz.
- **With a stronger effect of dopamine on the cortex's input to the STN** (`beta_ctx_stn=BETA_CTX_STN_STRONG`), a second option we'd
  planned to run, 21 of the 28 hold. TI cells then fire faster than TA cells, and the STN goes up 4.1 times.
- **The counts aren't a grade.** The checks share simulations, so they aren't independent.

An AI agent that hadn't worked on this code also wrote a second simulator from the paper's tables, which isn't in this repository. It gives the same resting rates, and SNr
rates within about 1 Hz of ours in the action trials, so a slip in our code is less likely.

**The runs:** December 25 and 26, 2026, in double precision, about 17 hours of CPU time. Since then only names, comments and file locations
have changed in the code they use. `RL_DBS_WORKERS` sets how many networks run at once, and finished ones are kept in `runs/lindahl2016-cache/`:

```python
from adapters.lindahl2016_panels import cells, conditions, inhibition, selection

activation, slow = {"settle_s": 2.0, "record_s": 20.0}, {"settle_s": 2.0, "record_s": 80.0}
both, steady, lost = {"channels": "D1+D2"}, {"modulated": False}, {"dop": 0.0}
no_msn = {"g_scale": {"D1-D1": 0.0, "D1-D2": 0.0, "D2-D1": 0.0, "D2-D2": 0.0}}
no_fsn = {"g_scale": {"FSN-D1": 0.0, "FSN-D2": 0.0}}

def network(**option):      # option: beta_ctx_stn=-1.1538 for the second option
    return conditions({"networks": 3, "cells": 300, "pairs": 100, "base": {"scale": 1.0}, "conditions": [
        {"name": "ctl_act", **activation, "network": {}},
        {"name": "les_act", **activation, "network": {**lost, **option}},
        {"name": "ctl_act_flat", **activation, "network": steady},
        {"name": "ctl_slow", **slow, "network": {"state": "slow"}},
        {"name": "les_slow", **slow, "network": {"state": "slow", **lost, **option}}],
        "compare": [["ctl_act", "les_act"], ["ctl_slow", "les_slow"], ["ctl_act_flat", "les_act"]]}, seed=501)

def striatum():             # about 20 minutes of CPU time
    return inhibition({"networks": 3, **activation, "cells": 300, "base": {"scale": 0.0395, "modulated": False},
                       "levels": [0.8, 1.0, 1.25, 1.5]}, seed=501)

def actions():
    return selection({"networks": 3, "settle_s": 2.0, "base": {"scale": 0.25}, "levels": [1.0, 1.6667, 2.3333, 3.0], "share": 0.2,
                      "trials": 20, "reference": {**both, **steady}, "reference_s": 20.0, "cells": 300, "conditions": [
        {"name": "d1_only", "network": {"channels": "D1", **steady}},
        {"name": "control", "network": {**both, **steady}},
        {"name": "no_msn", "network": {**both, **steady, **no_msn}},
        {"name": "no_fsn", "network": {**both, **steady, **no_fsn}},
        {"name": "lesion", "network": {**both, **lost}},
        {"name": "ctx_d1", "network": {**both, **lost, "restore": ["CTX-D1"]}},
        {"name": "ctx_d2", "network": {**both, **lost, "restore": ["CTX-D2"]}}],
        "compare": [["d1_only", "control"], ["control", "no_msn"], ["control", "no_fsn"], ["control", "lesion"],
                    ["lesion", "ctx_d1"], ["lesion", "ctx_d2"]]}, seed=501)

if __name__ == "__main__":
    for run in (lambda: cells({"dt_ms": 0.1}, seed=0), striatum, network, actions):
        table = run()["features"]
        print(dict(zip(table["x"], table["y"])))
```

## What hasn't been run

These are built, with their checks written down, and on hold. Nothing here says how they'd come out:

- **undoing one change at a time** in the network without dopamine, and what that does to synchrony (Fig. 4B)
- **making one connection stronger or removing it, or silencing one nucleus** (Fig. 8B and 8C, Tables 10 and 11)
- **a faster synapse from TA cells to the striatum**, and other inputs to the TA cells (Fig. 9A, 9B and 9F)

We have no runs planned for the STN as a stop signal, bursts into part of the striatum (Fig. 5B and 5C), driving a nucleus
with current (Table 11) or Fig. 9E: we didn't find the sizes they need in the paper. Delays from the cortex (Fig. 9C and 9D) can
be set with `ext_delay`, but we have no check for them. And nothing has been compared with a value from a plot.

## What we chose

Values we didn't find in the paper, places where we settled on one way to read it, and one change of our own to an equation:

| What | Ours |
| --- | --- |
| dopamine's effect on the cortex's input to the STN | -0.45, from Table 9. `BETA_CTX_STN_STRONG` is the other option |
| the side of v_b on which the fast-spiking cell's recovery term acts | above it, which is a change of ours to the paper's equation. `fsn_recovery="below"` is the other option |
| STN reset after a spike at w < 0 | V_r + max(w - 15, 20). `stn_reset_rule=False` always resets to V_r |
| magnesium in Eq. 4 | 1 mM (`mg_mM`) |
| the cortex's input to a D1, D2 or STN cell | one train of spikes opens both its AMPA and its NMDA synapses |
| order within a spike in Eq. 5 and 6 | u jumps before it's used |
| where striatal cells sit | each group in order on a ring |
| which cells connect | different ones where there are enough within reach, otherwise some connect more than once. No cell connects to itself |
| smaller networks | every group shrinks by the same factor; contacts per cell stay |
| integration | fourth-order Runge-Kutta, 0.1 ms steps, spikes on the grid |
| start and run length | random voltages between rest and threshold; the first 2 s are dropped |
| cortical rhythm | one square wave for every group that gets it, which starts high. In the whole-network runs, the network with dopamine gets it too |
| coherence | windows of 128 or 2048 samples that don't overlap, averaged over 100 random pairs |
| phases | second-order Butterworth filter, run forwards and backwards |
| oscillation index | Welch spectra of up to 300 cells per group, with the mean removed |
| striatal inhibition | input rates of cortical activation, without its rhythm; a source's effect is the rate without any inhibition minus the rate with that source alone |
| action trials | the 20 Hz rhythm is on without dopamine, as in the paper, and off with it; the two actions' cells are mixed; extra input goes to D1 and D2 cells only (the paper also raises it for fast-spiking and STN cells, and we didn't find by how much); 4 input levels and 20 trials per pair, where the paper has 7 and 80 |

## You could help by

- telling us where one of these settings is given, if we missed it
- trying another layout of the two actions in the striatum, over more networks and trials
- looking for why our fast-spiking and SNr cells fire too fast
