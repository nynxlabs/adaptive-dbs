# Popovych & Tass 2018: four stimulation sites along the STN

> **in progress. a difference here may well be ours, not the paper's.**

**Status: built, not compared.** The network, the four sites and the measures are written, and their tests pass. They check our code, not
the paper's results. We haven't run the paper's conditions yet, so there are no scores to show.

The paper gives four groups of STN cells their own feedback signal, each with a different delay, and asks whether that pulls the cells
apart or splits them into clusters. We wrote this from the paper and its supplement only (Popovych & Tass 2018, Front Physiol 9:46, CC BY
4.0), and haven't looked for or opened any code for it.

The equations, wiring and cells are the ones of [popovych2019](../popovych2019/README.md), checked against this paper's own text and Table S1.

| Set | GPe to STN strength | The paper's network |
| --- | --- | --- |
| `WEAK` | 1.28 nS/um2 | bursts together weakly, on and off |
| `IRREGULAR` | 1.38 nS/um2 | bursts together, at irregular intervals |
| `PERIODIC` | 1.7 nS/um2 | bursts together, with intervals that switch between two values |

- `params.py`: the three sets
- `controlled.py`: `MultisitePlant`, the shared `Plant` interface with the four sites on board
- `analysis.py`: the order parameters R2 and R4, burst rates, how far the intervals are from alternating, and the time shift between two clusters
- [`adapters/popovych2018_panels.py`](../../../adapters/popovych2018_panels.py): the paper's conditions without stimulation and with smooth stimulation

**The feedback law runs inside the plant**, as it would in a device. The shared interface carries one amplitude, and this needs four smooth signals at
once. So you hand the plant a law, such as [the paper's](../../../controllers/parkinsons/popovych2018/README.md), and a command's
`amplitude` is the law's gain K. A plant starts from a fresh, unsynchronized network;
to start from a settled one, hand it saved states as `spun_up`, as the panels do. With the sites on, a simulated second takes about 7 s on one CPU thread of a busy machine.

```python
from adapters.interface import StimCommand
from controllers.parkinsons.popovych2018 import MultisiteFeedback
from plants.parkinsons.popovych2018 import IRREGULAR, MultisiteConfig, MultisitePlant

law = MultisiteFeedback(tau_ms=72.0, differential=False, rate_hz=13000.0)
plant = MultisitePlant(law, MultisiteConfig(network=IRREGULAR), seed=0)
plant.step(0.5, StimCommand(amplitude=10.0, on=True))
```

```bash
uv run pytest -q plants/parkinsons/popovych2018 tests/test_multisite_feedback.py tests/test_wave_free.py
```

## What we couldn't find in the paper, and what we chose

The solver, the starting state, and what counts as a spike and a burst are as on
[the 2019 page](../popovych2019/README.md#what-we-couldnt-find-in-the-paper-and-what-we-chose). The rest:

| Open | Ours |
| --- | --- |
| the pulse's rate, its widths and the ratio of its two halves | only the smooth stimulation is here. The paper refers to two earlier papers for the details, so adding their pulse is a next step |
| the filter's period at 1.28 and 1.7 nS/um2 | one over the paper's burst rates, 9.91 and 9.06 Hz |
| which networks | where the paper calls the network synchronized, ones [without a wave](../popovych2019/README.md#the-wave-free-networks) round the ring. We haven't picked them yet |
| how often the smooth signals are refreshed | at every LFP sample, 1/13 ms |
| how the shift between two clusters is read | from the mean phases of the ring's two halves, split where each half is most in step |

## You could help by

- telling us where one of these settings is given, if we missed it
- running the smooth conditions and telling us what you get
