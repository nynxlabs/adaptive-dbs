# plants/parkinsons/dovzhenok2013

> **in progress. a difference here may well be ours, not the paper's.**

**Parts of a circuit, not one you can run yet.** They come from Dovzhenok, Park, Worth & Rubchinsky, "Failure of Delayed Feedback Deep Brain
Stimulation for Intermittent Pathological Synchronization in Parkinson's Disease" (2013, PLoS ONE 8:e58264, CC BY 4.0,
[doi](https://doi.org/10.1371/journal.pone.0058264)). The network has ten STN and ten GPe cells on a ring. The paper asks whether delayed
feedback, which feeds a delayed copy of the brain's own signal back as stimulation, still breaks up synchrony that comes and goes.

It's a different paper from [Dovzhenok & Rubchinsky 2012](../dovzhenok2012/README.md), the model of tremor.

**State: built, parts only.** The equations are all here, but we have only some of the numbers that go into them. So the network hasn't been
simulated, and we can't say anything yet about how it behaves or about the paper's results. We haven't looked for or opened any code for it.

## What's here

| File | Holds | What you can use it for |
| --- | --- | --- |
| `model.py` | `Network`: the equations of both cell types, the synapses and the wiring, for many settings side by side | simulating this network, once you give it a full set of parameters |
| `electrodes.py` | what an electrode records, which cells it reaches, and the paper's five arrangements | recording from and stimulating any ring of ten cells |
| `params.py` | a list of everything the equations need, all of it required | seeing what a full set has to hold |
| `park2011.py` | twelve values from the paper this one takes its parameters from, and a list of what's missing | a start on that set |
| `controlled.py` | `DovzhenokPlant`, the shared `Plant` interface | connecting controllers later. It needs the parameters too |
| `toy.py` | made-up parameters for our tests. They model nothing: never report a result from them | trying the code |

Two more parts live elsewhere:

- [The feedback](../../../controllers/parkinsons/dovzhenok2013/README.md), which works on any simulated signal.
- [`adapters/dovzhenok2013_panels.py`](../../../adapters/dovzhenok2013_panels.py), which closes the loop. It also has the paper's measure of
  synchrony, `n_components`: how many principal components it takes to cover 80% of the cells' variation. Fewer means more in step. You
  can use it on any circuit that records single cells.

## Scores so far

**11 of 11 checks pass, and none of them simulates anything.** Ten compare how much of the STN each electrode arrangement stimulates with the
captions of Figs. 5 and 6 (30% to 90%). One is plain arithmetic: half of the 100 ms period is the 50 ms delay of Fig. 4. We chose how the
stimulation spreads with those captions in hand, so this checks how we read the setup. It says nothing about the paper's results.

The comparisons with the paper's results are written and haven't been run, because they need the full set of parameters.

## What's missing

The paper takes its parameters from Park, Worth & Rubchinsky 2011 (Phys Rev E 83:042901,
[free to read](https://pmc.ncbi.nlm.nih.gov/articles/PMC3100589/)). Its note [11] gives twelve values, the ones it changed, and names two
earlier papers for the rest: Best et al. 2007 for the neurons and Terman et al. 2002 for the synapses. This version uses neither. Seven of the
twelve have a place in our equations. We haven't settled where the other five go. Each belongs to one slow gate of a cell.

| We still need | For |
| --- | --- |
| the capacitance, most conductances, every reversal potential, and most of the calcium constants | both cell types |
| the gating functions and their time constants | both cell types |
| the reversal potentials, opening rates and thresholds, one closing rate, and the constants of the activation curve | both synapses |

That's 53 entries, and `park2011.missing()` lists them. We don't fill them in from memory or from a similar model.

Park et al. 2011 isn't openly licensed, so we took facts only, in our own words, from the authors' manuscript on PubMed Central.

## What we chose

- **Spread of the stimulation.** Each electrode's current reaches its neighbours once, and the weights wrap around the ring.
- **Integration:** fixed-step RK4, at a step you give.
- **Starting state:** each voltage is drawn from a range you give, and everything else starts at its steady value. There's no noise, so a seed changes
  only this.
- **Two of the twelve values:** in `park2011.py`, those marked "our reading" are where we chose which of our parameters they belong to.
- **Pulses** are our addition. The paper stimulates only with its feedback current. `DovzhenokPlant` takes pulse trains so other controllers can
  drive the network, and you give their ranges and starting settings. The recorded signal is sampled at single instants, so it can miss a short pulse.

## You could help by

- reading Best et al. 2007 and Terman et al. 2002 and telling us the values, with the table or equation each one comes from;
- telling us the section, if one of the papers here does say something we've missed.

## Tests

```bash
uv run pytest -q plants/parkinsons/dovzhenok2013 tests/test_dovzhenok2013_controller.py tests/test_dovzhenok2013_panels.py
```

They check the code on made-up parameters, not the paper's results.
