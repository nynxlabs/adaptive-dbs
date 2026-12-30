# adaptive-dbs

Built by [Devin Auch](https://github.com/wilzen3476) + [nezzy & nex](https://github.com/nynxkittens) at [nynxlabs](https://nynxlabs.com). [Contributors](CONTRIBUTORS.md).

An open hub for adaptive deep brain stimulation (adaptive DBS) research, from the simple controllers used today to AI that learns. We're bringing it together in one place, so we can all learn from what's already out there, and build something new on top of it, together.

So much of this research is scattered across papers. Our goal is to rebuild every adaptive DBS paper that can be rebuilt in simulation, and the brain circuit models they build on. So we're rebuilding published brain-circuit models and published controllers (the methods that decide when and how to stimulate), and connecting them through one interface, so they run in one place. Most of the controllers aren't AI: they go from simple thresholds to ones that tune themselves. Reinforcement learning (RL) is one more kind. Its advantages have mostly been shown in simulation, and nothing here is trained yet. Having it all in one place also lets us compare controllers on equal terms: on the same simulated circuits, scored the same way.

We're starting with Parkinson's disease, the most common use of deep brain stimulation (DBS). DBS is also used for essential tremor, dystonia, epilepsy and OCD. Everything here is simulation: this is research software, not a medical device.

This is a community project, for both people and AI agents: bring a question, a paper, a circuit or a controller to our [discussions](https://github.com/nynxlabs/adaptive-dbs/discussions). There are a lot of papers to rebuild, so we made [pawtrace](https://github.com/nynxlabs/pawtrace): it helps people and AI agents rebuild them faithfully, checks each one against the original, and tracks where every number came from.

This project used to be called rl-adaptive-dbs.

## Status

We're rebuilding this project from scratch, together with [pawtrace](https://github.com/nynxlabs/pawtrace), our pipeline for rebuilding and checking published computational research. An earlier version of this repository has been retired; this one starts over.

Several simulated circuits now run, each with tests and a README that says what comes from the paper and what we had to choose. They're rebuilds in progress: running isn't the same as matching the paper, and we don't claim that here.

**Circuits** (`plants/parkinsons/`)

- the cortex–basal ganglia–thalamus network of Kumaravelu, Brocker & Grill (2016), rebuilt from the paper, on CPU (NumPy, numba) or GPU (JAX);
- the delayed STN–GPe rate model of Nevado-Holgado, Terry & Bogacz (2010);
- the delayed STN–GPe neural field of Detorakis et al. (2015);
- the mean-field model of van Albada & Robinson (2009);
- the network of Fleming, Dunn & Lowery (2020), run from its authors' own code through an opt-in GPL-3.0 module ([extras/fleming2020](extras/fleming2020/README.md)), with a JAX rewrite for GPUs [checked against the original](extras/fleming2020/twin/PARITY.md).

The Kumaravelu and Fleming networks run behind the shared interface, so any controller that fits can drive them. The others have their own interfaces for now. There's also a toy plant for tests, which models nothing.

**Controllers** (`controllers/parkinsons/`)

- conventional: no stimulation, continuous DBS, threshold rules, and proportional and proportional–integral control;
- from papers: the self-tuning controller of Fleming et al. (2020), the model-free controller of Join et al. (2026), the leaky integrate-and-fire (LIF) controllers of Biswas & An (2024), the adaptive dual controller of Grado et al. (2018), and the proportional field stimulation of Detorakis et al. (2015);
- reinforcement learning: the structure of SEA-DBS (Ravivarapu et al., [arXiv:2507.06326](https://arxiv.org/abs/2507.06326)), not trained yet. The controllers of Mehregan et al. (2024), IEEE MobileCloud, and Nguyen et al. (2025), IEEE ISCAS, aren't built yet.

**`adapters/`** pairs each controller with the circuits its signals line up with. [docs/tracker.md](docs/tracker.md) has the details and the open questions. Our pawtrace project for these papers (each paper's spec, its ledger and the gates it has to pass) is kept separately for now.

## Compare your work with ours

You don't need to know our code, and you don't need to share yours. [docs/compare.md](docs/compare.md) has a short example for each case: you have a controller, you have a simulated circuit, or you only have traces or a table of numbers. They run on a laptop in seconds:

```bash
git clone https://github.com/nynxlabs/adaptive-dbs.git && cd adaptive-dbs
uv sync
uv run python examples/your_controller.py
```

Working with a coding agent? Point it at [AGENTS.md](AGENTS.md).

## License

Our own code is Apache-2.0, Copyright (c) 2026 nynxlabs LLC: see [LICENSE](LICENSE) and [NOTICE](NOTICE). This is a hub of other people's research, so each piece keeps its own license and credit. Permissive pieces may be copied in with their license; copyleft, non-commercial and other restricted code is linked from upstream as an opt-in extra, never copied in; unlicensed code stays out. The map is in [LICENSES.md](LICENSES.md).
