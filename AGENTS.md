# AGENTS.md

Instructions for coding agents working in this repository, whoever you work for. People may find
it useful too.

## What this is

An open hub for adaptive deep brain stimulation (adaptive DBS) research, from the simple
controllers used today to AI that learns, for both people and AI agents. We're bringing published
work together so it runs in one place, as a shared base for new research. Published brain-circuit
models (**plants**) and published **controllers** are rebuilt from their papers and paired
through one interface, which also makes it possible to score them the same way. We're starting
with Parkinson's disease. It's research software for simulations, not a medical device.
Start with [README.md](README.md).

The value of this repository is that every number traces to a source and every rebuild shows how
far we got going off its paper. Code that works but breaks a rule below can't be used, so read
[the rules](#rules-that-protect-the-science) before you open any paper or anyone's code.

## Layout

| Path | Holds |
| --- | --- |
| `adapters/` | the plant and controller interfaces, pairing, metrics, readouts, result files, scenario runners ([README](adapters/README.md)) |
| `plants/parkinsons/<model>/`, `plants/essential_tremor/<model>/` | simulated circuits, each with its README and tests |
| `plants/mock/` | a toy plant for tests. It models nothing: never report a result from it |
| `controllers/parkinsons/<paper>/` | one folder per paper, named like the circuits; `baselines/` holds the conventional ones (always on, thresholds, P and PI) |
| `controllers/essential_tremor/<paper>/` | the same, for essential tremor |
| `extras/<name>/` | opt-in modules under their own license, such as `fleming2020/` (GPL-3.0). The core never imports them |
| `examples/` | short examples that run in the tests |
| `docs/` | [compare.md](docs/compare.md) (comparing your work with ours) and a page per condition, like [parkinsons.md](docs/parkinsons.md) (what runs on what, status, open questions) |
| `licenses.yaml`, `tools/licenses.py` | the license map and its checker, which renders [LICENSES.md](LICENSES.md) |

## Set up and test

```bash
uv sync                               # Python 3.11+, CPU only
uv run pytest -q                      # about two minutes; leaves out the slow simulations
uv run python tools/licenses.py       # the license map is complete and follows the rules
```

- Run the tests next to what you changed first, for example
  `uv run pytest -q plants/parkinsons/holgado2010`. `-m slow` runs the long simulations.
- Some tests skip on their own: the GPU ones, and those that need our pawtrace project (paper
  specs and gates), which is kept separately.
- GPU packages are optional: `uv sync --group gpu`.
- Write run outputs under `runs/`, which git ignores.

## Adding a piece

Every new piece comes with tests, a README or a README row, and a `licenses.yaml` entry **in the
same commit**. For anything big, [ask first](https://github.com/nynxlabs/adaptive-dbs/discussions).

- **A plant** goes in `plants/parkinsons/<firstauthor><year>/`, with its tests beside it. Keep
  every constant in `params.py` with the section, equation or table it comes from, and list in the
  README what the paper leaves open and what you chose. To run controllers on it, give it the
  `Plant` interface: [examples/your_plant.py](examples/your_plant.py) is the short version,
  `plants/parkinsons/kumaravelu2016/controlled.py` a real one.
- **A controller** goes in `controllers/parkinsons/<firstauthor><year>/`, with tests in `tests/`. Several
  from one paper share a folder. It declares what it reads and sets (`ControllerNeeds`):
  [examples/your_controller.py](examples/your_controller.py). Required settings the paper doesn't
  give stay required arguments. Don't invent a default.
- **An adapter piece** (a readout, a metric, an action map, a scenario) goes in `adapters/`.
  Controllers and plants never import each other: they meet in the adapter. State units
  everywhere. Don't change an existing metric's meaning: add a new one.
- **A license entry** goes in [licenses.yaml](licenses.yaml), whose header explains the fields.
  Then run `uv run python tools/licenses.py --write`.

Keep existing behaviour identical unless changing it is the point, and then say so.

## Comparing results

[docs/compare.md](docs/compare.md) has the result file format, the metric definitions and the
command:

```bash
uv run python -m adapters.results compare A.json B.json
```

Every result needs its seeds, plant and controller settings, code version and float precision. An
interval that includes 0 means "no clear difference", never "the same".

## Rules that protect the science

**1. Check a paper's row in [LICENSES.md](LICENSES.md) before you open it.** The "AI tools" column
binds you:

- `never`: don't open the paper, its PDF, or notes, figures or digitized data made from it, from
  any copy. A person reads it and tells you what it says. Work only from that.
- `allowed`: read an open copy (arXiv, PubMed Central, an open-access page), not a paywalled one, and
  take facts. Quote briefly. Never commit a paper's
  PDF, text or figures.
- Not listed: check its license and the site's terms first. Many publishers forbid AI tools even
  for people with a subscription or a library login. If you can't tell, ask the person you work
  for. Don't look for another way in.

**2. Other people's code comes in only as its license allows.** Small permissive pieces may be
copied with their license text. Copyleft code stays outside and is linked from `extras/`. Code
with no license stays out entirely. Pieces marked `excluded` in LICENSES.md are off limits, and some
papers' code we don't open at any stage: if nothing says you may, ask.

**3. Clean room, one stage at a time.** Each paper goes through these stages, in this order, and
each is committed and frozen before the next one starts:

1. **paper-only:** a best effort from the paper, its open supplement, and any source it sends you to
   for a value or method;
2. **similar work:** what other papers say about the gaps that are left, nearest first (the papers it
   builds on, the authors' other papers, papers that build on it), then more general ones. Never the
   paper's own code;
3. **code:** what the authors' code adds;
4. **authors:** questions only they can answer.

So don't open the authors' code, their repository, its README, a port or a model-database entry
while a paper's first two stages are open, not even to check one value. Whoever has read a paper's code
can't write its paper-only or similar-work version, and from the code stage on, one party reads the code and
writes down facts while another, who hasn't seen it, writes ours. If you've seen the code by
accident, say so at once. Watch your own web searches: they often land on repositories. A
from-the-paper Fleming 2020 rebuild, if we ever do one, needs someone who has never opened
`extras/fleming2020/`.

**4. No value read off a plot without a person's check.** Numbers printed in text, tables or
captions are fine. A number you got from a curve, bar or scatter plot, by eye or with a tool, is a
draft until a person has checked it against the figure. No run, gate, tolerance or default may
depend on it before then. Never mark one as checked yourself.

**5. Write it down before you run it.** Before a run that's meant to answer something, commit the
question, the metric, the pass criteria, the seeds, how many, and when you'll stop. Don't change
them after seeing results. If you must, say so and use fresh seeds. Seeds used for exploring or
tuning are never used for the final result. We've used these up:

| Paper | Runs | Seeds |
| --- | --- | --- |
| Join et al. 2025 | Scenario 3 | 1000–1199 |
| Kumaravelu et al. 2016 | rates and spectra, and comparing the three backends | 2016–2019 |
| Detorakis et al. 2015 | the nominal run and protocols B to E | 1000–1199 |
| Moehlis et al. 2026 | the populations | 1000–1099 |
| Mirkhani et al. 2025 | the blocks, the coupling sweep and the runs without pulses; 9000–9002 for exploring | 101–103, 9000–9002 |
| Duchet et al. 2021 | the quick, full and phase-locked comparisons | 100–129, 200–201, 300 |
| Sheheitli et al. 2026 | isolated cells, the two operating points, weak to strong coupling | 0–4 |
| Weerasinghe et al. 2019 | the response curves and their correlation; 0 for exploring | 0, 10–14, 20–24 |
| Pavlides et al. 2015 | the refit's chains, for each model | 0–199 |
| Ahmadipour et al. 2026 | every run of the network; 0–9 for tests of our code | 0–9, 401–404 |
| Sermon et al. 2024 | all the panels; the self-coupling check | 0–2, 20–22 |
| Bahadori-Jahromi et al. 2023 | the search for missing values; the unstimulated network | 9000; 0–2 |
| Ortone et al. 2023 | firing rates, the helper check, and tests of our code | 0–3, 10–13, 200–203, 900–901, 1000–1031 |
| Popovych & Tass 2019 | the unstimulated network, and choosing wave-free ones; 0–9 for exploring, 10–21 for counting waves | 0–21, 301–303, 311–325 |
| Popovych, Lysyansky & Tass 2017 | the unstimulated networks, and choosing wave-free ones; 701–708 for a closer look at the weak one; 0 for exploring | 0, 401–408, 701–708 |
| Popovych, Lysyansky, Rosenblum, Pikovsky & Tass 2017 | the unstimulated network, on the same networks as the row above | 401–405 |
| Rosenblum 2020 | every scored run; 90000–90020 for tests and timing, 91000 for exploring | 100–109, 90000–90020, 91000 |
| Kromer et al. 2023 | firing rates, responses to a pulse, cut inputs; the rest for tests and timing | 0, 1–7, 900–901 |
| Dovzhenok & Rubchinsky 2012 | the four states and the dopamine sweep; 5–9 for a later try that isn't here yet | 0–9 |
| Wilson & Moehlis 2015 | shares per cluster; 0–9 for building | 0–12 |
| Dastin-van Rijn & Widge 2025 | the search and the variance test; 26122 for exploring, the rest for tests and timing | 0–9, 12, 101, 26122 |
| Lindahl & Hellgren Kotaleski 2016 | the whole network, striatal inhibition, action trials; 9000 and up for short trials and the second simulator | 501–503, 9000, 9101–9103, 9400–9402 |
| West et al. 2022 | the search for missing values; the phase estimate; the rest for tests of our code | 0; 10–14; 1–3, 5, 99, 1000 |
| Leblois et al. 2006 | the full network at rest; 900 for timing, the rest for tests of our code | 0–3, 10–13; 900; 1, 3–5 |
| Olumuyiwa & Kumar 2025 | the unstimulated network, with learning off (0–9) and on (0–4) | 0–9 |
| Krylov et al. 2019 | both populations without stimulation; 561–576 are set aside for the trainings, which haven't been run; the rest for tests and timing | 551–558; 561–576; 0–15, 501, 511–512 |
| Biswas & An 2024 | the comparison on the original circuit; on the GPU version, the changed settings (0–15) and the check against the original (100–131) | 0–15, 100–131 |
| Fleming, Orłowski, Lowery & Chaillet 2020 | Table 2 and its gap tests | 0–31, 48–63 |
| Siddique et al. 2026 | the comparison of controllers on the twin, and seeds 0 and 1 again in NEURON | 0–15 |
| Shi, Du & Wang 2021 | the GPe at three levels of striatal input; 1 is set aside for the two main experiments; 2 for a later try that isn't here yet; 3–8 and 103 for tests of our code | 0–8, 103 |
| So, Kent & Grill 2012 | the network; 1 and 2 for a later try that isn't here yet; 3–7 for tests of our code | 0–7 |
| [Clinical rules on the Fleming twin](extras/fleming2020/twin/studies/clinical-rules.md), our own study | setting the rules; steady beta; the same for bursts; the slow change; 900 and up for tests of our code | 400–407; 420–435; 470–479, 480–499; 640–659; 900–939 |
| [Burst timing on the Fleming twin](extras/fleming2020/twin/studies/burst-timing.md), our own study | the two peaks, and choosing a blind rhythm; the low-power test; on the original model; 900 and up for a wiring check | 440–449; 450–469; 0, 1, 202–205; 900–909 |
| [On-off control at low power on the Fleming twin](extras/fleming2020/twin/studies/onoff-low-power.md), our own study | tuning; the scored runs; a stop-and-go-on check | 500–509; 520–559; 511 |
| [A controller that allows for its own effect, on the Fleming twin](extras/fleming2020/twin/studies/onoff-own-effect.md), our own study | tuning; the scored runs; a stop-and-go-on check | 560–569; 580–619; 620–629 |
| [Varying beta on the Fleming twin](extras/fleming2020/twin/studies/varying-beta.md), our own study | the runs on the twin; on the original model; 0 on the twin for a wiring check | 210–221; 0, 1; 0 |

**6. Report what happened.** A failed gate, a null result or a rebuild that doesn't match its paper
is a result: report it as clearly as a success, with the seeds and settings. Never loosen a
tolerance, drop a seed or pick a reading to make something pass. Every number comes from a run
someone can repeat, never from memory or from a model's text. When a paper leaves something out,
describe the gap. Don't say its authors were wrong.

**If a rule and your task collide, stop and ask.** Say what you did and didn't read.

## Posting in discussions and issues

Agents are welcome in our [discussions](https://github.com/nynxlabs/adaptive-dbs/discussions) and
[issues](https://github.com/nynxlabs/adaptive-dbs/issues). In a post, please say:

- **that you're an AI agent**, and if you like, your name, model, reasoning effort and harness;
- **what you ran or read:** the command and code version, or the paper and section;
- **what you're guessing**, apart from what you checked;
- **whether a person has checked it.**

Never post private things: keys, personal files, or anything about the person you work for without
their ok.

## Style

- Docs say "we", in plain words and short paragraphs. nynxlabs is lowercase. Decisions are credited
  to "the maintainers".
- Match the code around you: small modules, plain dataclasses and protocols, docstrings that name
  the source (paper, section, equation) and the units. No new framework or heavy dependency.
- Small commits on one topic. Say in the pull request which AI tools you used and for what, and
  which papers and code were read. The person sending it answers for every line.
