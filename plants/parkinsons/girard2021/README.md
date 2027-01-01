# plants/parkinsons/girard2021

> **in progress. a difference here may well be ours, not the paper's.**

**Parts of a circuit, not one you can run yet.** They come from the spiking basal ganglia network of Girard, Liénard, Gutierrez, Delord &
Doya, "A biologically constrained spiking neural network model of the primate basal ganglia with overlapping pathways exhibits action
selection" (2021, Eur J Neurosci 53:2254, CC BY 4.0, [doi](https://doi.org/10.1111/ejn.14869)). The network has five groups of cells of the
macaque's basal ganglia (MSN and FSI in the striatum, STN, GPe and GPi), driven by two inputs from the cortex and one from the thalamus. The
paper asks whether the circuit can choose between actions when its direct and indirect pathways overlap.

**State: built, parts only.** There is no network, no `Plant` class and nothing to compare with the paper yet, so there are no scores. We
worked from the paper and its supplement alone. We haven't opened the authors' code or data.

## What's here

| Part | From | What you can use it for |
| --- | --- | --- |
| how many synapses a cell gets from each group, and which cells they come from | Eq. 4, Tables 1 and 2, Fig. 1a | wiring a network of this kind, once you choose the number of boutons |
| how much of a synapse's signal reaches the cell body | Eqs. 5 and 6, Table 1 | weighing a synapse by where it sits on the dendrite |
| the cell, one leaky integrate-and-fire type per group | Eq. 2, section 2.3 | simulating single cells, once you choose a threshold and an input |
| the input rates of the selection test | section 3.3 | driving a network with two competing options |
| efficiency and distortion, the two selection scores | Eqs. 9 to 11 | scoring how well any circuit with a GPi picks one option |

One check against the paper's text is in the tests: the three source counts it prints (70, 39 and 30 cells) lie within what our Eq. 4 gives
over the ranges of Table 2.

## What's missing

The paper studies fifteen versions of the network, each with its own set of values. Table 2 has the lowest and highest value over the fifteen.
To run one version, we'd still need:

| We didn't find | What it's needed for |
| --- | --- |
| the number of boutons in any one version, and a range for PTN to STN and GPe to the striatum | every connection |
| where the synapses sit in any one version, and a range for 9 of the 24 connections | how strong a connection is |
| the firing thresholds of any one version | every cell's rate |
| the constant input to each group in any one version | the rates at rest |
| the transmission delays | rhythms, beta included |
| the formula of a synapse's signal over time, and how its "half-time" is defined | how strong a connection is |

We don't fill these with the middle of each range. The fifteen versions are matched sets, so that would be a sixteenth one.

**Next:** the network builds on two earlier papers, Liénard & Girard 2014 and Liénard, Cos & Girard 2017, which the paper names as the source of
its parameters and delays. We haven't opened them yet.

**For stimulation:** the paper is about a healthy animal and has no stimulation. We put it on the Parkinson's page because its STN and GPe are
the areas the other circuits there model. Stimulating it would be our addition.

## Our choices

- **Connections.** We list all 24 that Fig. 1a draws, and take focused (within one option) or diffuse (across all) from its arrows.
- **Input cells.** There are 12,000 per input. We didn't find whether that's for each option or in total, so you pass the number in.
- **Repeated sources.** We didn't find whether a cell may be drawn twice for the same target, so you choose. With more than about
  205 boutons for MSN to GPi, our draw needs more cells than one option has, so it only works with repeats. It can also pick the target cell itself.
- **After a spike,** the voltage stays at rest for the 2 ms refractory period.
- **A draw** between two options is an efficiency difference under a margin you pass in. Section 3.3 uses 0.05.
- **The third option.** The selection test has three, two of them competing. Pass only those two to our scores.
- **Distortion when no option is selected** isn't defined, and adds nothing to the total.

## Files

- `params.py`: the constants, connections and ranges, each with its table or section.
- `parts.py`: the parts above.
- `test_girard2021.py`: their tests. Run them with `uv run pytest -q plants/parkinsons/girard2021`.
