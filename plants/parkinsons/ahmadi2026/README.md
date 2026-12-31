# Ahmadi, Madadi Asl & Valizadeh 2026: pulses timed to a network's rhythm

**In progress. A difference here may well be ours, not the paper's.**

**Where it stands: built, not compared.** The network, its measures and the figures' protocols are written, and their tests pass.
The tests check our code against the paper's equations and small made-up examples. We haven't run the paper's experiments yet, so
there are no scores to show.

800 excitatory and 200 inhibitory exponential integrate-and-fire cells, randomly connected, all driven by the same constant
current with a little noise of their own. The paper reports a population rhythm near 27 Hz in this network, and asks what a short
current pulse into every cell does to it at each phase of the cycle. We wrote this from the paper only (arXiv
[2608.15081](https://arxiv.org/abs/2608.15081), CC BY 4.0), and haven't opened its authors' code.

## Know before you use it

- **It isn't a basal ganglia circuit.** It's a generic cortical-style network, with no subthalamic nucleus or pallidum.
  Parkinson's disease is the paper's motivation, and the only reason it sits in `plants/parkinsons/`. A folder for generic
  networks, such as `plants/generic/`, would describe it better; we haven't moved it.
- **No controller comes with it.** The paper defines the phase of a pulse from the last population peak. We didn't find how that
  peak is picked, or anything that tracks the phase while the network runs. Our protocols find it by repeating the run with the same
  noise, which a simulation can do and a controller can't.
- **Stimulation is a current into every cell alike**, in pA. There is no electrode or tissue in the model.

## What's here

- `params.py`: constants with their sources
- `model.py`: `Wiring` (one random network) and `Network` (0.01 ms steps, numba); `Network.copy()` gives a twin with the same noise
- `analysis.py`: the paper's measures (population Fano factor, interval variation, spectrum, phase and amplitude responses) and our
  peak finder
- `controlled.py`: `AhmadiPlant`, the shared `Plant` interface, in 1 ms steps, amplitude in pA
- `adapters/ahmadi2026_panels.py`: the protocols of Figs. 2 to 7

```bash
uv run pytest -q plants/parkinsons/ahmadi2026 tests/test_ahmadi2026_panels.py
```

## What we couldn't find in the paper, and what we chose

| Open | What we do |
| --- | --- |
| The voltage where a spike is cut off | 0 mV, from the documentation of the simulator's neuron model named in Sec. 2.6 (`threshold` uses V_th, Sec. 2.1, instead) |
| How long a noise value is held | 0.1 ms, separate for each cell |
| Starting voltages | the leak potential (`uniform` is the other) |
| Wiring rule beyond the probability | pair by pair, no self-connections |
| Unit, bins and cells behind the population Fano factor | spike counts of all cells in 1 ms bins; the percentage of cells, and the two cell groups apart, are reported beside it |
| Length of the spectrum's segments | 512 ms |
| How a population peak is found | Gaussian smoothing (2 ms), peaks above the mean and at least half a cycle apart |
| The cycle length T0 | the unpulsed run's interval after the same peak (`mean` is the other; with it, a late pulse can land after the next peak when that cycle is short, and the peak after is read instead) |
| Timing of repeated pulses | half a cycle after the next peak of the run so far |

Not built yet: the sweep of the inhibitory time constant (Fig. 10B; `tau_in` is a setting) and the response curves after five and
ten pulses (Figs. 8, 9).

## What's next

1. Run the network without pulses and compare its rhythm and synchrony with the paper's. We wrote down what counts as a match
   ahead of that run; those criteria are kept separately for now, and we'll publish them with the numbers.
2. If the rhythm is there, run the single and repeated pulses.
3. Publish the numbers here, whether they match or not.

## You could help by

**Without code**

- **Finding something we missed.** Read the paper (it's free) next to the table above. If it does say one of these things, tell us
  the section.
- **Checking our constants.** Compare `params.py` with the paper's Table 1 and the sections it names. It's a list of numbers.
- **Reading one plot.** What are the label and tick numbers on the activity axis in the lower plot of Fig. 2A? That could tell us the
  unit behind the population Fano factor. We need a person's eyes for this one, not an AI tool's.

**With code**

- **Building the same network a second way**, from the paper only (in NEST or Brian, for example), so we can compare the two.
- **Adding the missing parts:** the sweep in Fig. 10B, or the response curves in Figs. 8 and 9.
- **Writing a controller that finds the phase live**, reading only past activity from `AhmadiPlant`. That would be new work, not
  part of rebuilding this paper.

If you write code for the rebuild, please don't open the authors' code first: this version has to come from the paper alone
([why](../../../AGENTS.md#rules-that-protect-the-science), rule 3). Tell us what you're picking up, or what you found, in our
[discussions](https://github.com/nynxlabs/adaptive-dbs/discussions).
