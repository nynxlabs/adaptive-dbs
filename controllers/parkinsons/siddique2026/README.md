# controllers/parkinsons/siddique2026

> **in progress. a difference here may well be ours, not the paper's.**

**Status: being checked.** It runs on [the Fleming, Dunn & Lowery 2020 circuit](../../../docs/parkinsons.md#fleming-dunn--lowery-2020),
on its GPU version and in the original simulator, [with scores so far](#where-it-stands).

The SiLIF-DBS controller of Siddique, Orłowski, Zhang & An (2026), ICONS 2026
([arXiv 2607.05453](https://arxiv.org/abs/2607.05453)): an artificial neuron, made to be built as a small chip, turns beta
into spikes, and the rate of its spikes sets the strength of the stimulation. This is the software model. We're also building
[the neuron out of transistors](../../../extras/siddique2026_circuit/README.md), in simulation. In our own code and
words, from the arXiv version alone. We found no code for it.

```python
from controllers.parkinsons.siddique2026 import SilifController
```

`SilifController` (`silif.py`) follows Eq. (8)-(17), with the values of Table II. Every 20 ms it reads the beta amplitude, runs the neuron
for the next 20 ms, estimates its spike rate over the last 100 ms, and sets a current from 0 to 3 mA. The comparison with other
controllers is `adapters/scenarios/siddique2026.py`.

## What we chose

We didn't find these in the paper, or had to read them one way. All were set before the runs, and none is tuned to a result.

| | Our choice | We also ran |
| --- | --- | --- |
| How beta becomes the neuron's input (`input_map`, `gain`) | 10 nA × how far beta is above the threshold, as a share of the threshold | beta over threshold, or a constant current, both only above it; a gain of 0.3 or 3 |
| The neuron's tuning voltage in the loop (`v_rf`) | 0.26 V | 0.27 and 0.2356 V |
| Threshold (`threshold_uV`) | 0.104 µV | 0.0304 µV |
| Eq. (14) (`m7_square`) | as printed | a change of ours, `"rectified"` |
| When a new strength starts (`causal`) | in the same 20 ms | 20 ms later |
| Brain circuit's cortical drive | constant | the bursts that come with the circuit's own code |
| Always-on stimulation | 2.5 mA, 130 Hz, 60 µs | |
| On-off and dual-threshold controllers | Fleming, Dunn & Lowery's, 0.24 mA a step, at 0.104 µV (and 0.05207 µV for the lower one) | |
| Length and seeds | 30 s, 4 seeds | 16 seeds for the check against the original simulator |

## Where it stands

**In the loop, 8 of our 10 checks pass. On the neuron alone, 0 of 2.** The checks were written before the runs in the loop, for the constant
drive. We applied the same ten to the bursts after we'd seen results, and 8 pass there too.

- **The neuron alone:** it fires at 176 Hz at 0.26 V and 10 nA. The paper's number is 150 Hz, and our check allows 10%. The other check is
  about how the rate changes with the tuning voltage. Ours doesn't follow the paper's yet, so before you change `v_rf`, look at what it does:
  `SilifNeuron(v_rf).firing_rate(10e-9)`. We knew our rates when we wrote these two checks.
- **In the loop, two miss:** one compares the efficiency of two controllers, which in our runs depends on settings we chose. The other asks for
  beta above the threshold at no more than half of the readings. Ours is at 60% with a constant drive, and 52% with bursts.

Power is in % of always-on stimulation. Efficiency is Eq. (20) as printed, in %/µW. Ours are means over 4 seeds on the GPU version,
with the sd in brackets:

| | Power, paper | Constant drive | Bursts | Efficiency, paper | Constant drive | Bursts |
| --- | --- | --- | --- | --- | --- | --- |
| Always on | 100 | 100 | 100 | 1.80 | 1.12 (0.05) | 1.73 (0.10) |
| On-off | 41 | 52.4 (0.7) | 39.5 (0.4) | 8.10 | 4.75 (0.21) | 9.19 (0.32) |
| Dual-threshold | 52 | 62.4 (1.7) | 52.3 (0.5) | 5.70 | 3.43 (0.22) | 6.11 (0.33) |
| SiLIF | 25 | 35.3 (0.5) | 28.9 (0.6) | 5.85 | 7.53 (0.26) | 13.47 (0.52) |

How to read it:

- **These numbers don't say which controller is more efficient.** That changes with settings we chose: over the nine other settings we ran for
  SiLIF, with a constant drive, its power goes from 6 to 74% and its efficiency from 2.0 to 71. None of them has been adopted.
- **Read efficiency together with the beta that's left.** With a constant drive, in % of no stimulation: always on 27, on-off 61, dual-threshold 52, SiLIF 65. With
  bursts: 42, 88, 78 and 95.
- **The limits aren't the same for all.** On-off and dual-threshold move by 0.24 mA a step at most. SiLIF has no such limit.

### The same runs in the original simulator

We ran the four controllers and no stimulation in NEURON too, the simulator of the circuit's own code, with 2 seeds, and compared them
with the GPU version. With a constant drive, always-on and no stimulation are runs we already had, and we reran their first
second to check them. The limits were set before each set of runs. All of the numbers we compared agree: 6 for SiLIF and 12 for the other
two with a constant drive, and 20 over all five with bursts. This checks our GPU version, not the paper. The nine other settings ran on the GPU version only.

| NEURON, 2 seeds | Power, constant drive | Power, bursts | Efficiency, constant drive | Efficiency, bursts |
| --- | --- | --- | --- | --- |
| Always on | 100 | 100 | 1.12 | 1.68 |
| On-off | 50.6 | 41.8 | 4.76 | 8.42 |
| Dual-threshold | 61.5 | 53.7 | 3.48 | 5.63 |
| SiLIF | 35.3 | 28.0 | 7.66 | 13.15 |

With bursts, the five numbers for always-on, on-off and dual-threshold stimulation are within 7% of the paper's. That doesn't tell us which
drive the paper used.

## Run it

Both need [the Fleming circuit installed](../../../extras/fleming2020/README.md#install). The runners are
`extras/fleming2020/twin/studies/siddique2026.py` (GPU, many copies at once) and `extras/fleming2020/siddique2026_neuron.py` (NEURON, hours per run).
The NEURON one runs in order: the burst runs start only once the constant-drive runs agree with the GPU version and its four `prove` steps pass,
and those need saved runs of always-on and no stimulation from `extras/fleming2020/biswas2024_panel.py`.

Without the circuit installed, the tests run the controller alone: `uv run pytest -q tests/test_silif_siddique2026.py tests/test_scenario_siddique2026.py`.

## Patents

- [US 10,596,379](https://patents.google.com/patent/US10596379) (Newronika) describes setting stimulation from the power in a frequency band, between a lowest and a highest value. This
  controller also gives more as beta rises, up to a limit, but through a neuron's spike rate.
- The application [US 2023/0191130](https://patents.google.com/patent/US20230191130A1) (Purdue University) describes, in broad terms, watching for
  abnormal activity and answering with stimulation of more than two levels.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
