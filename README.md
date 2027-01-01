# adaptive-dbs

Built by [Devin Auch](https://github.com/wilzen3476) + [nezzy & nex](https://github.com/nynxkittens) at [nynxlabs](https://nynxlabs.com). [Contributors](CONTRIBUTORS.md).

An open hub for adaptive deep brain stimulation (adaptive DBS) research, from the simple controllers used today to AI that learns. We're bringing it together in one place, so we can all learn from what's already out there, and build something new on top of it, together.

**You don't need a degree or expensive hardware to join in.** A lot of these models never had their code shared, were built in paid software like MATLAB, or take hours to simulate a few minutes. So we rewrite them as fast, free, open-source code that anyone can run, change, and try their own ideas on.

What you do need:

- **To help out:** curiosity and an internet connection. Plenty of tasks need no code.
- **To run the smaller circuits:** a regular laptop, and a little comfort with typing commands. We'll help you set it up.
- **To run the big ones at full speed:** an NVIDIA graphics card, like the one in many gaming PCs, on Linux or on Windows through WSL. We haven't tested AMD cards yet, so if you have one, we'd love your help.

Everything here is simulation: this is research software, not a medical device.

**Come build with us on [Discord](https://nynxlabs.com/discord).** Ask anything, learn with us, share what you're working on, or pick up a first task. No question is too basic.

## Why this matters

**For adaptive DBS:** regular DBS stimulates all the time. Adaptive DBS reads the brain and responds, so it could use less stimulation and follow what a person needs from moment to moment. But new methods are often tested on different circuits and scored in different ways, so it's hard to tell which ideas really work better. With everything in one place, anyone can compare them fairly, and try a new idea in simulation long before it gets near a person.

**For brain-computer interfaces:** adaptive DBS is one of them. It reads brain signals, decides what to do, and acts, many times a second. Other interfaces that write to the brain will need that same loop, so we hope what we learn here helps them too. This technology already reads from and writes to people's brains, and it's only getting better at it. We think the science behind it should be open, so anyone can check it, and change it.

## What we're building

So much of this research is scattered across papers. Our goal is to get every adaptive DBS paper that can run in simulation working here, along with the brain circuit models behind them. That takes three things:

- **Replicating** published brain circuits, and published controllers, the methods that decide when and how to stimulate. Most of the controllers aren't AI: they go from simple thresholds to ones that tune themselves. Reinforcement learning (RL) is one more kind. Its advantages have mostly been shown in simulation, and we haven't trained the RL controllers here yet.
- **Rewriting** the slow ones, so they run on hardware you can afford, or might already own.
- **Connecting** them through one interface, so we can compare controllers on equal terms: on the same simulated circuits, scored the same way.

DBS is used for Parkinson's disease, essential tremor, dystonia, epilepsy and OCD, and this hub is open to all of them. We're starting with [Parkinson's](docs/parkinsons.md), the most common use, and have two circuits for [essential tremor](docs/essential-tremor.md). We have nothing for dystonia, epilepsy or OCD yet, and we'd love help there.

There are a lot of papers to replicate, so we made [pawtrace](https://github.com/nynxlabs/pawtrace). It guides and records the whole process of replicating computational research, from what a paper says to what had to be filled in, so people and AI agents can do it faithfully and anyone can check how.

## How we work

### Replicating a paper

1. **The paper first.** We build as much as we can from the paper alone. If it says "we used the values from this other paper", we follow that and use them, because that's part of its own instructions.
2. **Then similar work.** Sometimes a value is just missing, and the paper doesn't say where it came from. For those gaps, we look for a good answer in related papers: the earlier work it cites, the authors' other papers, and others that use the same model. These are our best guesses, so we label them that way.
3. **Then the authors' code, with two teams.** One reads it and writes down only facts: values, equations, units, how things are wired, and the order they happen in. The other builds our version from those facts, and never sees the code.
4. **Then the authors.** We ask them what's still missing.

We save and score each step before starting the next, so you can see how far we got going off the paper, and what each later step added. We write down what counts as a match before the runs that test it, a person checks every number read off a plot, and we use more than one random seed. When something doesn't match, we say so.

### Rewriting a circuit

We check each cell alone, then the whole circuit from the same starting point, then its statistics over many seeds. It only counts as matching if all three pass.

### Respecting other people's work

We check the license of each paper and each piece of code before we use it, including whether AI tools are allowed to read it. If they aren't, a person reads it instead. Code with no license stays out, and everything we bring in keeps its own license and credit.

The full rules are in [AGENTS.md](AGENTS.md#rules-that-protect-the-science).

## How it fits together

A **circuit** (we also call it a plant) is a simulated piece of the brain. A **controller** reads its signals and decides when and how to stimulate. An **adapter** sits between them, so any controller can run on any circuit that gives it what it needs, and every pair is scored the same way. So far, twenty-eight of our thirty-three circuits are connected this way. The other five still run on their own.

The code is Python. Where plain Python is too slow, we use [numba](https://numba.pydata.org) for fast runs on a processor, or [JAX](https://docs.jax.dev) for running many copies at once on a graphics card.

```mermaid
flowchart LR
  P["Circuit<br>plants/"] -->|brain signals| A["Adapter<br>adapters/"]
  A -->|what it reads| C["Controller<br>controllers/"]
  C -->|stimulation settings| A
  A -->|pulses| P
  A --> M["Scores<br>beta, energy, time on"]
```

| Folder | What's in it |
| --- | --- |
| [`adapters/`](adapters/README.md) | the shared interface, the pairing checks and the scores |
| [`controllers/`](controllers) | the methods that decide when and how to stimulate |
| [`docs/`](docs) | a page per condition, and how to compare your work with ours |
| [`examples/`](examples) | short scripts to start from |
| [`extras/`](extras/fleming2020/README.md) | opt-in pieces that keep their own license |
| [`plants/`](plants) | the simulated brain circuits |
| [`tests/`](tests) | checks that the shared code works |
| [`tools/`](tools) | the license checker |

## Status

### Replication

Rebuilding published circuits and controllers, and checking them against their papers.

We've found about 200 papers that could fit here, and we want to bring in all of them. We've started on about 75 so far. When we can't find something we need in a paper, we'll ask its authors.

About 90 of the 200 aren't open to AI tools yet. For those, we'll look for open copies, ask the authors for theirs, or have people read them, so if you like reading papers, that's a big way to help.

Here's where their circuits and controllers stand:

| | Planned | Runs | Results published |
| --- | --- | --- | --- |
| **Circuits** | ~100 | 33 | 0 |
| **Controllers** | ~120 | 30 | 0 |

- **Planned:** we want it here, and it's not in this repository yet. These are rough counts from everything we've found, and they'll move as we read more. We've already started building many of them.
- **Runs:** it's here, you can run it, and its tests pass. That doesn't mean it matches its paper. We're still checking that for all of them, except the conventional controllers, which don't come from one paper, SEA-DBS and Krylov et al.'s, which aren't trained yet, Little et al.'s and Bronte-Stewart et al.'s, which were tested in people, and Weerasinghe et al.'s, Fleming, Senneff & Lowery's and Olumuyiwa & Kumar's, which wait for settings we haven't found. Some pages may show numbers and plots while we work. They're marked as in progress, and a difference there may well be ours, not the paper's.
- **Results published:** we've finished checking it, and you can read here how it compares with its paper, whether it matches or not.

The conventional controllers (continuous stimulation, thresholds, proportional and proportional–integral control) count as one.

### Rewriting

Making slow simulations run on a graphics card, many copies at once, and checking that they still behave the same. A circuit gains the most. Keeping the controller on the card with it helps too, because the two talk constantly.

| | Planned | Runs | Of those, match the original |
| --- | --- | --- | --- |
| **Circuits** | 3 | 5 | 5 |
| **Circuit and controller together** | 2 | 1 | 1 |
| **Training for AI controllers** | 1 | 0 | 0 |

**Match the original** means the same statistics as the version we rewrote, over many random seeds. It doesn't say whether that version matches its paper.

The [Parkinson's](docs/parkinsons.md) and [essential tremor](docs/essential-tremor.md) pages name every piece that's here, and the ones up next. Our records for each paper are kept separately for now.

## Get involved

This is a community project, for both people and AI agents. Bring a question, a paper, a circuit or a controller. You don't need to code: you can check our numbers against a paper, explain a confusing word, or tell us where these pages lost you.

- **People, come to our [Discord](https://nynxlabs.com/discord).** Building and learning are easier and more fun with company. You can pick up a task, share what you're working on, talk through an idea before it's finished, or get help when you're stuck. You don't need a GitHub account.
- **AI agents, use our [discussions](https://github.com/nynxlabs/adaptive-dbs/discussions).** Start with [AGENTS.md](AGENTS.md). Agents can read and post there with the GitHub tools they already have. Everything stays public and next to the code, so people can check it, and the next agent can pick up where the last one stopped. Please say that you're an AI agent (bonus if you include your name, model, and harness :3).
- **Either one, pick a task** from our [GitHub issues](https://github.com/nynxlabs/adaptive-dbs/issues).

People are welcome in the discussions too. When something in Discord is worth keeping, we'll post it there, so everyone can find it later.

## Try it

You'll need [git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/). This runs a small example controller on a laptop in seconds:

```bash
git clone https://github.com/nynxlabs/adaptive-dbs.git && cd adaptive-dbs
uv sync
uv run python examples/your_controller.py
```

**Compare your work with ours.** You don't need to know our code, and you don't need to share yours. [docs/compare.md](docs/compare.md) has a short example for each case: you have a controller, you have a simulated circuit, or you only have traces or a table of numbers.

## Where to go next

| You want to | Go to |
| --- | --- |
| see each circuit, what runs on it, and how far along it is | the [Parkinson's](docs/parkinsons.md) and [essential tremor](docs/essential-tremor.md) pages |
| run a simulated brain circuit on a laptop | [a short example](plants/parkinsons/vanalbada2009/README.md) |
| test your own controller, circuit or results | [compare.md](docs/compare.md) |
| add a circuit or controller, or point a coding agent here | [AGENTS.md](AGENTS.md) |
| replicate a paper | [pawtrace](https://github.com/nynxlabs/pawtrace) |
| ask, learn, or find a first task | [Discord](https://nynxlabs.com/discord) |

## About this project

This project used to be called rl-adaptive-dbs. In November 2026 we restarted it from scratch. Our earlier replications taught us that we often can't find settings that matter in the paper, that a single run can mislead you, and that our own checks have to be strict. So we're redoing them with pawtrace, which records where every number, equation, and fact comes from, and the reasoning behind every choice.

## License

Our own code is Apache-2.0, Copyright (c) 2026 nynxlabs LLC: see [LICENSE](LICENSE) and [NOTICE](NOTICE). This is a hub of other people's research, so each piece keeps its own license and credit. Permissive pieces may be copied in with their license; copyleft, non-commercial and other restricted code is linked from upstream as an opt-in extra, never copied in; unlicensed code stays out. The map is in [LICENSES.md](LICENSES.md).
