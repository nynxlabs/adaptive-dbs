# Parkinson's disease

This is where the hub starts. Parkinson's is the most common use of deep brain stimulation (DBS),
and it's what almost everything here is about so far. [Essential tremor](essential-tremor.md) has its own page.

Many people with Parkinson's have a strong rhythm of about 13 to 30 beats per second, called **beta**,
in a group of deep brain areas called the basal ganglia. It's linked to slowness and stiffness, and
DBS can weaken it. That's why many adaptive controllers read beta to decide when and how to
stimulate.

Everything here is simulation: this is research software, not a medical device.

## Environments, and what runs on each

An environment is a simulated brain circuit. A controller reads its activity and decides how to
stimulate it. The STN (subthalamic nucleus) and GPe (external globus pallidus) are two parts of the basal ganglia.

**New here?** Start with [van Albada & Robinson 2009](#van-albada--robinson-2009), whose short example
runs in about a second. The furthest along come first, and ties go alphabetically.

How far along each piece is:

- **planned:** next in line, with nothing to run yet.
- **runs:** you can run it, and its tests pass. We haven't started checking it against a paper, or
  there's no paper to check it against.
- **being checked:** it runs, and we're checking it against its paper. Any numbers or plots are in
  progress: a difference there may well be ours, not the paper's.
- **results published:** the check is finished, and you can read here how it compares with its paper
  or reference data.
- **matches the original:** for GPU versions, the same statistics as the version we rewrote. It
  doesn't say whether that version matches its paper.

### Ahmadipour et al. 2026

Single spiking cells: 13,872 of them, in the striatum, GPe and STN, with connections from the STN that weaken or
strengthen as they're used. The paper asks how much of the STN has to be stimulated to bring beta down. A simulated second
takes about 5 seconds on one processor core.

- [The circuit](../plants/parkinsons/ahmadipour2026/README.md): **being checked**. Going off the paper, 40 of our 45 checks
  pass so far ([scores so far](../plants/parkinsons/ahmadipour2026/README.md#how-far-we-got)).

The paper's stimulation is always on, so it has no controller of its own. You can [try yours](compare.md).

### Bahadori-Jahromi et al. 2023

Single spiking cells: 481 of them, in the striatum, GPe, STN, GPi and thalamus. A simulated second takes about 9 seconds on one processor core.

- [The circuit](../plants/parkinsons/bahadori2023/README.md): **being checked**. We didn't find ten of its values in the paper, so we
  searched for them. With the best ones so far, 4 of our 12 checks pass ([scores so far](../plants/parkinsons/bahadori2023/README.md#scores-so-far)).

| Runs on it | What it does | State |
| --- | --- | --- |
| [Bahadori-Jahromi et al. 2023](../controllers/parkinsons/bahadori2023/README.md) | sets the strength of the stimulation in proportion to how far beta is above a target; not compared with the paper yet | runs |

### Detorakis et al. 2015

The STN and GPe, spread out in space. Small, and stimulated with light instead of electric pulses.

- [The circuit](../plants/parkinsons/detorakis2015/README.md): **being checked**. Going off the paper, it passes
  25 of our 31 checks, and 26 or 27 with facts from the authors' code
  ([scores so far](../plants/parkinsons/detorakis2015/README.md#scores-so-far)).
- [GPU version](../plants/parkinsons/detorakis2015/PARITY.md): **matches the original**, our own processor version, over 64 noise runs.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Detorakis et al. 2015](../controllers/parkinsons/detorakis2015/README.md) | light in proportion to activity, at each point in space | being checked |

### Dovzhenok & Rubchinsky 2012

Three spiking cells: one in the STN, one in the GPe, and one that stands for the rest of the loop through the thalamus and cortex. It's
about tremor, 4 to 8 beats per second, rather than beta. Small: a simulated second takes about 0.2 seconds on one processor core.

- [The circuit](../plants/parkinsons/dovzhenok2012/README.md): **being checked**. Going off the paper, 13 of our 17 checks pass so far, but
  our version doesn't show the tremor yet ([scores so far](../plants/parkinsons/dovzhenok2012/README.md#scores-so-far)).

The paper doesn't stimulate it, so it has no controller of its own. We added a simple input, so you can
[try yours](compare.md).

### Fleming, Dunn & Lowery 2020

Single spiking cells, with the fibers DBS acts on. Controllers can change the strength of the
stimulation only. This one is the authors' own code, linked rather than copied. It's slow, so we
rewrote it for graphics cards.

- [The circuit](../extras/fleming2020/README.md): **being checked**. The first check, beta with DBS off
  and on, scores 6 of 6 on seed 0, and 10 of 10 new seeds pass too ([results so far](../extras/fleming2020/README.md#results)).
- [GPU version](../extras/fleming2020/twin/PARITY.md): **matches the original**, the authors' code, over 16
  seeds in double precision.
- [GPU version with a controller](../extras/fleming2020/twin/PARITY.md): **matches the original**, on
  all 19 measures we chose beforehand, with five control settings.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Biswas & An 2024](../controllers/parkinsons/biswas2024/README.md) | a simple artificial neuron that fires when beta is high | being checked |
| [Bronte-Stewart et al. 2020](../controllers/parkinsons/brontestewart2020/README.md) | raises the strength above one beta level, lowers it below another; tested in people | runs |
| [Fleming, Orłowski, Lowery & Chaillet 2020](../controllers/parkinsons/fleming2020selftuning/README.md) | stimulates in proportion to beta, and tunes itself | being checked |
| [Little et al. 2013](../controllers/parkinsons/little2013/README.md) | on above one beta level, off below it, with ramps; tested in people | runs |
| [Siddique et al. 2026](../controllers/parkinsons/siddique2026/README.md) | an artificial neuron, made to be built as a small chip, turns beta into spikes, and its spike rate sets the strength | being checked |

Biswas & An's controllers pass 16 of our 18 checks on the mean of 10 seeds. Most of those ask about order, and the sizes mostly don't
match yet ([results so far](../controllers/parkinsons/biswas2024/README.md#where-it-stands)).

The self-tuning controller passes all 13 of our checks, which compare the order of the controllers in the paper's Table 2.
Five of its ten errors are within half to double the printed value ([results so far](../controllers/parkinsons/fleming2020selftuning/README.md#where-it-stands)).
Siddique et al.'s controller passes 8 of 10 checks in the loop, and 0 of 2 on its neuron alone ([results so far](../controllers/parkinsons/siddique2026/README.md#where-it-stands)).

Little's and Bronte-Stewart's rules come from studies in people, so there's no simulated result to match. In [our own study](../extras/fleming2020/twin/studies/clinical-rules.md)
we hold them against constant stimulation of the same power. We ran a third rule there too. It isn't published yet, so that comparison isn't complete. When beta changes slowly, the answer depends on which beta is counted.

In [another study of our own](../extras/fleming2020/twin/studies/burst-timing.md) we asked whether it matters when the pulses come, if beta comes in bursts. It can, but the answer depends on how strong the pulses are and on which beta is counted.
A simple on-off controller that had to [find the bursts by itself](../extras/fleming2020/twin/studies/onoff-low-power.md) wasn't 3 points better than a rhythm that never looks at beta, the margin we'd asked for.
[A second one](../extras/fleming2020/twin/studies/onoff-own-effect.md), which allows for its own effect on beta, came out 1.7 points better, and we can't tell if that reaches 3.

In [another study of our own](../extras/fleming2020/twin/studies/varying-beta.md) we changed the beta level during the run and left every setting of the LIF and self-tuning controllers alone.
The dual LIF ran there only with a current that ramps down. One more controller ran there too and isn't shown yet.

[Studies on the GPU version](../extras/fleming2020/twin/studies/README.md) have their own table.

| Planned on it | What it does | State |
| --- | --- | --- |
| [Fleming, Senneff & Lowery 2023](../controllers/parkinsons/fleming2023/README.md) | treats tremor at rest and beta during movement, and makes the pulses longer when they'd get too strong; tested on made-up signals so far | runs |

That paper adds motoneurons and a muscle to this circuit. We have only the last step, from spikes to muscle force, and
[its page](../controllers/parkinsons/fleming2023/README.md) lists what's missing.

### Holt & Netoff 2014

The average activity of two groups of cells, the STN and GPe, each described by how it responds to a pulse in the other. The paper uses this small
loop to ask where a 34 Hz rhythm comes from. It runs in well under a second.

- [The circuit](../plants/parkinsons/holt2014/README.md): **being checked**. Going off the paper, 5 of our 10 checks pass
  ([scores so far](../plants/parkinsons/holt2014/README.md#scores-so-far)). The paper's larger network and its results on stimulation aren't here.

No controller runs here: we didn't find how stimulation would act on this loop, and it isn't connected to our shared interface.

### Kromer, Bokil & Tass 2023

Single spiking cells: 100 in the STN and 300 in the GPe, on a line. The paper sends pulses to the cortex and asks what the responses say
about how the cells are wired. Small enough for a laptop.

- [The circuit](../plants/parkinsons/kromer2023/README.md): **being checked**. Three of our six sets of runs are done, and 15 of
  their 27 checks pass so far ([results so far](../plants/parkinsons/kromer2023/README.md#where-it-stands)). The other three haven't been run.

No controller runs here yet, so you can [try yours](compare.md). It can set when the cortical pulses come, not how strong they are.

### Krylov, Dylov & Rosenblum 2019

One thousand simple oscillators that spike regularly, or 5,000 that fire in bursts, all pulling each other into step. A general model of
cells in rhythm, not a basal ganglia circuit: Parkinson's is the paper's motivation. Small enough for a laptop.

- [The circuit](../plants/parkinsons/krylov2019/README.md): **being checked**. Without stimulation, 5 of 6 checks pass so far. The other 14 are
  about the trained controller and haven't been run ([scores so far](../plants/parkinsons/krylov2019/README.md#scores-so-far)).

| Runs on it | What it does | State |
| --- | --- | --- |
| [Krylov et al. 2019](../controllers/parkinsons/krylov2019/README.md) | reinforcement learning: sets the height of each pulse from the cells' recent average activity. No training has been run yet | runs |

### Kumaravelu et al. 2016

Single spiking cells, from cortex to thalamus.

- [The circuit](../plants/parkinsons/kumaravelu2016/README.md): **being checked**. Going off the paper, 5 of our 14 checks pass so far. In our
  build, cortex and striatum stay silent, and we're still working on that ([scores so far](../plants/parkinsons/kumaravelu2016/README.md#scores-so-far)).
- [GPU version](../plants/parkinsons/kumaravelu2016/PARITY.md): **matches the original**, our own processor version, over 16 seeds.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Conventional controllers](../controllers/parkinsons/baselines/README.md) | always on, on above a level, or in proportion to the signal | runs |

No paper's own controller runs here yet, so you can [try yours](compare.md). We plan to run these
six on it:

| Planned on it | What it does | State |
| --- | --- | --- |
| [Chen et al. 2026](../controllers/parkinsons/chen2026/README.md) | turns the DBS frequency up or down to hold beta at a target, with fuzzy rules that adjust how strongly it reacts; tested on made-up signals so far | runs |
| [Su et al. 2019](../controllers/parkinsons/su2019/README.md) | turns the DBS frequency up or down after each pulse, to hold beta at a target; tested on made-up plants so far | runs |
| [Zhu et al. 2021](../controllers/parkinsons/zhu2021/README.md) | the same idea, with a small neural network that learns while it runs and takes over; tested on made-up plants so far | runs |
| [SEA-DBS](../controllers/parkinsons/ravivarapu2025/README.md) | reinforcement learning; only its structure is here, never trained | runs |
| Mehregan et al. 2024 | reinforcement learning | planned |
| Nguyen et al. 2025 | reinforcement learning | planned |

Chen's, Su's and Zhu's papers name this circuit, and a follow-up paper says Nguyen's is built on it. For the other two it's our best guess:
the SEA-DBS paper doesn't name its circuit, and a person still has to read Mehregan's, because it
isn't open to AI tools. Nguyen's needs a person to read it too.

### Leblois et al. 2006

The average activity of two small loops, each through the cortex, striatum, STN, GPi and thalamus, or the same two loops as 10,000 noisy cells. The
paper asks how the loops choose between two actions, and how that choice is lost and a slow rhythm of about 11 Hz appears as dopamine falls. That
rhythm is below beta. A simulated second takes about 0.2 seconds for the small version and 9 for the large one, on one processor core.

- [The circuit](../plants/parkinsons/leblois2006/README.md): **being checked**. Going off the paper, 8 of our 12 checks pass on the small version, and
  3 of 9 on the large one at rest ([scores so far](../plants/parkinsons/leblois2006/README.md#scores-so-far)). The large one hasn't been
  run with less dopamine, or choosing between actions, yet.

The paper doesn't stimulate it, so it has no controller of its own. We added a simple input, so you can
[try yours](compare.md).

### Lindahl & Hellgren Kotaleski 2016

Single spiking cells: 80,000 of them, in the striatum, GPe, STN and SNr. The paper asks which of the changes that come with losing dopamine
make the network fire in step, and how it chooses between two actions. The largest circuit here: a simulated second takes up to 50 seconds on one
processor core, and a smaller copy is much faster.

- [The circuit](../plants/parkinsons/lindahl2016/README.md): **being checked**. Going off the paper, 22 of 28 checks on the whole network pass
  so far ([all scores so far](../plants/parkinsons/lindahl2016/README.md#how-far-we-got)). Some of its runs haven't been done yet.

No controller runs here yet, so you can [try yours](compare.md). The paper's stimulation is a steady current into one brain area, not pulses, so a
controller sets how strong that current is.

### Mirkhani et al. 2025

Two hundred simple oscillators that pull each other into step, with some noise, fitted by the paper to beta in 13 rats. A
model of the rhythm itself, with no brain areas in it. Small enough for a laptop.

- [The circuit](../plants/parkinsons/mirkhani2025/README.md): **being checked**. Our first scores are on its page.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Mirkhani et al. 2025](../controllers/parkinsons/mirkhani2025/README.md) | gives one pulse each time the rhythm reaches a chosen point in its cycle | being checked |

### Moehlis, Zimet & Rajabi 2026

One hundred spiking cells that pull each other into step, with some noise. They're the cells of the Zimet circuit, and here
they can also differ from each other, or connect through chemical synapses. A general model of cells that fire in
rhythm, not a basal ganglia circuit. Small enough for a laptop.

- [The circuit](../plants/parkinsons/moehlis2026/README.md): **being checked**. Our first scores are on its page.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Moehlis et al. 2026](../controllers/parkinsons/moehlis2026/README.md) | plays a short, low-energy waveform that drives the cells out of step and leaves no net charge behind, each time their average voltage crosses a level | being checked |

### Nevado-Holgado et al. 2010

The average activity of two areas, the STN and GPe. Small.

- [The circuit](../plants/parkinsons/holgado2010/README.md): **being checked**.
- [GPU version](../plants/parkinsons/holgado2010/PARITY.md): **matches the original**, our own processor version, over 64 seeds.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Join et al. 2025](../controllers/parkinsons/join2026/README.md) | corrects its error without a model of the brain | being checked |

### Olumuyiwa & Kumar 2025

Single spiking cells: 400 that excite and 100 that inhibit, wired at random. Some of their synapses learn from the order in which cells
fire, so the network can settle in step or out of step. A general network, not a basal ganglia circuit: Parkinson's is one of the conditions
the paper is about. Small: a simulated second takes about 0.1 seconds on one processor core.

- [The circuit](../plants/parkinsons/olumuyiwa2025/README.md): **being checked**. Without stimulation, and going off the paper, 7 of our 8 checks
  pass for one figure and 3 of 9 for another. Our cells fire more slowly than the paper's so far
  ([scores so far](../plants/parkinsons/olumuyiwa2025/README.md#scores-so-far)).

| Runs on it | What it does | State |
| --- | --- | --- |
| [Olumuyiwa & Kumar 2025](../controllers/parkinsons/olumuyiwa2025/README.md) | reads how fast the inhibitory cells fire, and sets the strength of pulses that push the cells out of step or back into it. Its comparisons wait for a setting we haven't found | runs |

### Ortone et al. 2023

Single spiking cells: 13,872 of them, in the striatum, GPe and STN. The paper has two loops of cells that each make a
beta rhythm, and asks what happens to them as dopamine is lost. A simulated second takes about 7 seconds on one processor core.

- [The circuit](../plants/parkinsons/ortone2023/README.md): **being checked**. Our first scores, for its firing
  rates, are on its page. We haven't looked at its beta yet.

The paper doesn't stimulate it, so it has no controller of its own. We added a simple input, so you can
[try yours](compare.md).

### Pavlides, Hogan & Bogacz 2015

The average activity of four groups of cells: the STN, the GPe and two in the cortex. Small. It comes as two models: in one the
cortex makes the beta rhythm and the STN and GPe follow it, and in the other the STN also feeds back to the cortex.

- [The circuit](../plants/parkinsons/pavlides2015/README.md): **being checked**. Going off the paper, 33 of our 38 checks pass so far
  ([scores](../plants/parkinsons/pavlides2015/README.md#how-far-we-got)).

The paper doesn't stimulate it, so it has no controller of its own. We added a simple input, so you can
[try yours](compare.md).

### Popovych & Tass 2019

Single spiking cells: 200 in the STN and 200 in the GPe, on two rings. Left alone, the STN cells burst together at about 10 Hz,
and the paper's controllers try to pull them apart. A simulated second takes about 4 seconds on one processor core.

- [The circuit](../plants/parkinsons/popovych2019/README.md): **being checked**. Without stimulation, 3 of 3 checks pass on
  networks we picked because no wave travels round their ring. Our first run, on networks we hadn't picked, passed 2 of 3
  ([both runs](../plants/parkinsons/popovych2019/README.md#where-it-stands)).

| Runs on it | What it does | State |
| --- | --- | --- |
| [Popovych & Tass 2019](../controllers/parkinsons/popovych2019/README.md) | steady pulses, or pulses sized by how the signal changed over a short delay; either can switch on and off with the signal. We haven't run its comparisons yet | runs |

### Popovych, Lysyansky & Tass 2017

The cells of the 2019 circuit above, with another connection strength: one where they burst together, and one where they do so only
weakly. The paper asks whether a pause inside each feedback pulse helps pull them apart.

- [The circuit](../plants/parkinsons/popovych2017/README.md): **being checked**. Without stimulation, 5 of 5 checks pass, with the
  synchronized networks picked because no wave travels round their ring
  ([scores so far](../plants/parkinsons/popovych2017/README.md#where-it-stands)).

| Runs on it | What it does | State |
| --- | --- | --- |
| [Popovych, Lysyansky & Tass 2017](../controllers/parkinsons/popovych2017/README.md) | pulses sized by the signal now and a short delay ago, in two ways, with a strength that goes up slowly. We haven't run its comparisons yet | runs |

### Popovych, Lysyansky, Rosenblum, Pikovsky & Tass 2017

The same two networks as the circuit above. The paper compares feedback as a smooth current with four kinds of pulses, and asks which ones
still pull the cells apart.

- [The circuit](../plants/parkinsons/popovych2017pulsatile/README.md): **being checked**. Without stimulation, 6 of 9 checks pass so far. The
  synchronized networks are the picked ones from above ([scores so far](../plants/parkinsons/popovych2017pulsatile/README.md#where-it-stands)).

| Runs on it | What it does | State |
| --- | --- | --- |
| [Popovych, Lysyansky, Rosenblum, Pikovsky & Tass 2017](../controllers/parkinsons/popovych2017pulsatile/README.md) | a current or pulses sized by the signal now and a short delay ago, in two ways; one of them can tune itself. We haven't run its comparisons yet | runs |

### Rosenblum 2020

Two groups of simple oscillators that pull each other into step: 1,000 that each follow a steady cycle, and 5,000 chaotic ones, whose cycles
never repeat exactly. A general model of a shared rhythm, with no brain areas in it: Parkinson's is the paper's motivation. Small enough for a laptop.

- [The circuit](../plants/parkinsons/rosenblum2020/README.md): **being checked**. Going off the paper, 28 of our 32 checks pass so far, and our
  pulses don't work yet when the oscillators pull on each other strongly ([scores so far](../plants/parkinsons/rosenblum2020/README.md#scores-so-far)).

| Runs on it | What it does | State |
| --- | --- | --- |
| [Rosenblum 2020](../controllers/parkinsons/rosenblum2020/README.md) | gives a few short pulses per cycle, at the point where they weaken the rhythm most, and finds that point and the strength by itself | being checked |

### Sermon et al. 2024

Fifty simple oscillators that pull on each other. Each stands for a cell, and the pull weakens as its synapses run out of the packets of
transmitter they release. Made to study the fast ringing, 200 to 400 times per second, that STN stimulation sets off, and why it slows down over minutes.
Small: a simulated second takes about 0.03 seconds on one processor core.

- [The circuit](../plants/parkinsons/sermon2024/README.md): **being checked**. Going off the paper, 25 of our 39 checks pass so far
  ([scores so far](../plants/parkinsons/sermon2024/README.md#scores-so-far)).

| Runs on it | What it does | State |
| --- | --- | --- |
| [Sermon et al. 2024](../controllers/parkinsons/sermon2024/README.md) | switches stimulation on and off at set times, or in short bursts; it doesn't read the brain | being checked |

### Sheheitli et al. 2026

Single spiking cells: 5,000 in the STN that excite each other, or a loop of 5,000 STN and 2,000 GPe cells. Made to study how cells that
fire in bursts together can produce beta and much faster activity at once.

- [The circuit](../plants/parkinsons/sheheitli2026/README.md): **being checked**. At its two operating points, 14 of 15
  checks pass so far ([results so far](../plants/parkinsons/sheheitli2026/README.md#where-it-stands)). The STN-GPe loop hasn't been run
  at full size yet.

No controller runs here yet, so you can [try yours](compare.md). The paper has no stimulation, so the pulses are our own addition.

### Shi, Du & Wang 2021

Single spiking cells: 30 of them, in the STN, GPe and GPi. The paper asks how inputs from the cortex and the striatum make the cells fire together,
and how they strengthen slow rhythms of 2 to 10 Hz, the range of tremor. Its cells are those of the So circuit below. Small: a simulated second takes
about 0.35 seconds on one processor core.

- [The circuit](../plants/parkinsons/shi2021/README.md): **being checked**. Its first check passes, 1 of 1. We've paused the main experiments,
  because our GPe cells fall silent at one end of the first one ([scores so far](../plants/parkinsons/shi2021/README.md#scores-so-far)).

No controller can run here yet: we found no stimulation in the paper, and we haven't added any.

### So, Kent & Grill 2012

Single spiking cells: 400 of them, in the STN, GPe, GPi and thalamus. It scores how well the thalamus passes on pulses from the cortex, and
stimulation or a lesion can reach any share of the cells. A simulated second takes about 2 seconds on one processor core.

- [The circuit](../plants/parkinsons/so2012/README.md): **being checked**. Going off the paper, 4 of 12 checks on the network pass so far. Our GPe
  and GPi cells fire much too fast, and we're still looking for why ([scores so far](../plants/parkinsons/so2012/README.md#scores-so-far)).

The paper's stimulation is always on, so it has no controller of its own. You can [try yours](compare.md).

### Tse, Ermentrout & Rubin 2026

The average activity of four groups of cells: the STN, one type of GPe cell and two types in the
striatum. Small, and it comes with models of a single cell. The paper asks when the STN weakens beta
and when it strengthens it. Its large spiking network isn't here.

- [The circuit](../plants/parkinsons/tse2026/README.md): **being checked**.

The paper doesn't stimulate it, so it has no controller of its own. We added a simple input, so you can
[try yours](compare.md).

### van Albada & Robinson 2009

The average activity of nine groups of cells. A good first one:
[a short example](../plants/parkinsons/vanalbada2009/README.md#try-it) runs in about a second.

- [The circuit](../plants/parkinsons/vanalbada2009/README.md): **being checked**. Our first scores are on its page.
- [GPU version](../plants/parkinsons/vanalbada2009/PARITY.md): **matches the original**, our own processor version, over 256 noise runs.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Grado et al. 2018](../controllers/parkinsons/grado2018/README.md) | learns good settings by trying them; our first scores are on its page | being checked |

### West et al. 2022

The average activity of nine groups of cells: four in the motor cortex, and one each in the striatum, GPe, STN, GPi and thalamus,
fitted by the paper to recordings from rats. Small enough for a laptop. We're still looking for two of its values, so you have to
choose them yourself.

- [The circuit](../plants/parkinsons/west2022/README.md): **being checked**. It passes 2 of our 24 checks, and 19 of them wait for
  those two values ([scores so far](../plants/parkinsons/west2022/README.md#scores-so-far)).

| Runs on it | What it does | State |
| --- | --- | --- |
| [West et al. 2022](../controllers/parkinsons/west2022/README.md) | reads the STN's beta, and when it gets strong, stimulates the cortex with a sine wave at a chosen point in the rhythm's cycle | being checked |

### Wilson & Moehlis 2015

One thousand identical spiking cells of one of two kinds (one from the thalamus), with some noise, under regular DBS pulses. The
paper asks when such pulses split the cells into a few equal groups, so they stop firing all together. The cells' own equations
come from similar work, not from the paper.

- [The circuit](../plants/parkinsons/wilson2015/README.md): **being checked**. It passes 18 of our 27 checks
  ([scores so far](../plants/parkinsons/wilson2015/README.md#how-it-compares-so-far)).

No controller runs here yet: the paper's pulses follow a fixed schedule, and the circuit isn't connected to our shared interface.

### Zimet, Rajabi & Moehlis 2025

One hundred identical spiking cells that pull each other into step, with some noise. A general model of
cells that fire in rhythm, not a basal ganglia circuit: synchrony in Parkinson's is the paper's motivation.
Small enough for a laptop.

- [The circuit](../plants/parkinsons/zimet2025/README.md): **being checked**. Our first scores are on its page.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Zimet et al. 2025](../controllers/parkinsons/zimet2025/README.md) | plays a short, low-energy waveform that drives the cells out of step, each time their average voltage crosses a level | being checked |

### Ahmadi et al. 2026

Single spiking cells: 800 that excite and 200 that inhibit, wired at random, with short pulses into all
of them at once. It's a generic cortical-style network, not a basal ganglia circuit; Parkinson's is what
the paper is about.

- [The circuit](../plants/parkinsons/ahmadi2026/README.md): **runs**. It's built, and nothing has been
  compared with the paper yet.

No controller runs here yet. Our version of the paper's protocols times each pulse by running the
simulation again, which a controller can't do.
[Ways to help](../plants/parkinsons/ahmadi2026/README.md#you-could-help-by).

### Dastin-van Rijn & Widge 2025, as test surfaces

Not a brain circuit, and not about Parkinson's in particular. Each surface stands for a made-up patient: it takes an amplitude and a pulse
width, and gives one noisy score. It's a quick place to try a controller that learns good settings by trying them.

- [The test surfaces](../controllers/parkinsons/dastin2025/README.md#what-it-is): **runs**.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Dastin-van Rijn & Widge 2025](../controllers/parkinsons/dastin2025/README.md) | learns good settings by trying them, in sessions of 150 trials. 8 of 16 and 7 of 10 checks pass so far, and some of the misses come from [our own misreadings](../controllers/parkinsons/dastin2025/README.md#what-we-got-wrong) | being checked |

### Moehlis, Zimet & Rajabi 2025

One hundred identical spiking cells that pull each other into step, with some noise. Like the Zimet circuit, it's
a general model of cells that fire in rhythm, not a basal ganglia circuit. Small enough for a laptop.

- [The circuit](../plants/parkinsons/moehlis2025/README.md): **runs**. It's built, and nothing has been
  compared with the paper yet.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Moehlis et al. 2025](../controllers/parkinsons/moehlis2025/README.md) | plays a short waveform that drives the cells out of step, each time their average voltage crosses a level; a simple formula stands in for the cheapest one | runs |

### Popovych & Tass 2018

The cells of the 2019 circuit, at three connection strengths and with four stimulation sites along the STN. The paper asks whether four
signals with different delays pull the cells apart, or split them into groups.

- [The circuit](../plants/parkinsons/popovych2018/README.md): **runs**. It's built, with the smooth stimulation only, and nothing has
  been compared with the paper yet.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Popovych & Tass 2018](../controllers/parkinsons/popovych2018/README.md) | sends each of the four sites the same signal with its own delay, reversed at two of them | runs |

## Parts of controllers

Pieces of published controllers that we can't run the way their papers do yet. We don't count them as controllers.

| Paper | What's here | What's missing |
| --- | --- | --- |
| [Cole et al. 2024](../controllers/parkinsons/cole2024/README.md) | a search for a good stimulation amplitude that tries to avoid unsafe ones, and its scores. Made in healthy rats, and not about Parkinson's in particular | the rats' scores its simulated subjects are fitted to, and the search's settings |
| [Dovzhenok et al. 2013](../controllers/parkinsons/dovzhenok2013/README.md) | delayed feedback: it filters the brain signal around one rhythm and sends back the difference between two delayed copies, as a continuous current with a limit. It works on any simulated signal | the circuit it was made for, and a way to send a continuous current through our shared interface |
| [Mohammed, Bayford & Demosthenous 2020](../controllers/parkinsons/mohammed2020/README.md) | pieces of a controller that estimates how parkinsonian the brain signal looks, and turns the DBS frequency up or down with if-then rules: the rule tables, the frequency bands and two scores for a detector | the patients' signals, the trained estimators, and most of the rules' fuzzy sets as numbers |
| [Siddique et al. 2026, transistors](../extras/siddique2026_circuit/README.md) | the artificial neuron of [their controller](../controllers/parkinsons/siddique2026/README.md) as a small simulated chip circuit, with tools to measure its rate, pulses and power | steady firing in our build, so nothing is compared with the paper yet |
| [Siddique, Zhang & An 2023](../controllers/parkinsons/siddique2023/README.md) | pieces of a detector, which reads when cells fire and says whether a simulated brain is healthy or parkinsonian: the sizes of its networks, an activation that sharpens into a spike, a test with noisy spike times, and nine scores for any detector | the spike times it was trained on, how they enter the network, and some of the training settings |
## Parts of circuits

Pieces of published circuits that don't run as a whole yet. We don't count them as circuits.

| Paper | What's here | What's missing |
| --- | --- | --- |
| [Corbit et al. 2016](../plants/parkinsons/corbit2016/README.md) | a loop of 56 cells between the GPe and the striatum, made to ask how beta grows there without dopamine: how the cells connect, the synapses, a rhythmic input, and two measures of how closely cells fire together that work on any circuit's spikes | the cells themselves, and the size of their steady input |
| [Dovzhenok et al. 2013](../plants/parkinsons/dovzhenok2013/README.md) | ten STN and ten GPe cells on a ring, made to ask whether delayed feedback still works when the cells fall in and out of step: the equations, the wiring, what the electrodes record and reach, and a measure of how closely cells move together that works on any circuit that records single cells | most of the cells' and synapses' values |
| [Girard et al. 2021](../plants/parkinsons/girard2021/README.md) | a basal ganglia network of a healthy macaque, made to study how it chooses between actions: how its cells connect, the single cells, and two scores for how clearly one option wins | the values of any one of its fifteen versions, and the delays |
| [Hahn & McIntyre 2010](../plants/parkinsons/hahn2010/README.md) | a network of 500 cells in the STN, GPe and GPi, fitted to recordings from parkinsonian monkeys, made to ask how DBS changes the GPi's bursts: the single cells, a synapse, part of the wiring, input spikes that follow a 16 Hz rhythm, and DBS that reaches part of the STN | some of the cells' and synapses' constants, the rest of the wiring, and the fitted networks |
| [Huang et al. 2026](../plants/parkinsons/huang2026/README.md) | a network of 200 spiking cells of 11 types, from the cortex to the thalamus, made to compare steady 130 Hz DBS with regular pulses of visual input: the single cells, the synapses' gates, the connection table and the stimulation pulses | how the cells' signals add up, which cell connects to which, and the random input to the cortex |
| [Nair & Chakravarthy 2024](../plants/parkinsons/nair2024/README.md) | a model that joins the cortex and the basal ganglia in a loop that moves an arm, made to ask how DBS changes tremor and slowness: a spiking cell, how dopamine changes the connections between the STN and GPe, the arm's geometry, how the DBS current spreads, and a measure of how closely cells fire together that works on any circuit's spikes | the STN and GPe network, the cortex, and the loop that moves the arm |
| [Wang et al. 2026](../plants/parkinsons/wang2026/README.md) | a network of nine cell groups, from the cortex to the thalamus plus the PPN, a brainstem area involved in movement and sleep: the wiring, the cortical cells, the synapse waveforms, the DBS pulses, and measures that work on any circuit that records single cells | the other seven cell groups, and how its synapses become currents |

## Measures

| Measure | What it does | State |
| --- | --- | --- |
| [Beta amplitude](../adapters/README.md) | how strong beta is; reproduces the values stored in the public PESD dataset to about 1e-4 | results published |
| [Koelman & Lowery 2019](../plants/parkinsons/koelman2019/README.md) | how closely cells fire in step with a rhythm, such as beta, on any circuit that records single cells. Some parts of the paper's STN and GPe network are there too, but not the cells, so it isn't a circuit you can run yet | runs |
| [Opri et al. 2025](../extras/fleming2020/README.md#dlep-panel-opri-et-al-2025) | the brain's response to each pulse, on the Fleming network | being checked |
| [Shi, Du & Wang 2021](../adapters/README.md) | how closely cells fire together, and how strong the slow rhythms of 2 to 10 Hz are, on any circuit that records single cells | runs |

## Open questions

Things to check, not findings. If one interests you, come help us figure it out.

- **Settings.** Papers that share a circuit may each run it with their own step length, signal and
  readout. Check these before training or comparing anything on it.
- **Actions.** For each learning controller, what exactly does the network output, and how does that
  become pulses?
- **Rewards.** Which constant policy, such as always on or always off, does each reward favour on our
  circuits? A learner that only finds that policy may still be doing what the reward asks.
- **Seeds.** How often does a result hold across seeds, rather than on one?
- **Thresholds.** Levels set from a run without stimulation may sit where the stimulated signal never
  returns. Check each circuit before using the default percentiles.
