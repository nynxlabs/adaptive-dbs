# Tracker

Where each piece of this repository stands. Everything here is a simulation, and running isn't the
same as matching the paper.

New to these names? [The Parkinson's page](parkinsons.md) explains each circuit and controller.

- **planned:** next in line, with nothing to run yet.
- **runs:** you can run it, and its tests pass. We haven't started checking it against a paper, or
  there's no paper to check it against.
- **being checked:** it runs, and we're checking it against its paper. Any numbers or plots are in
  progress: a difference there may well be ours, not the paper's.
- **results published:** the check is finished, and you can read here how it compares with its paper
  or reference data.
- **matches the original:** for rewrites, the same statistics as the version we rewrote. It doesn't
  say whether that version matches its paper.

## Circuits

| Piece | State | Notes |
| --- | --- | --- |
| [Kumaravelu et al. 2016](../plants/parkinsons/kumaravelu2016/README.md), cortex–basal ganglia–thalamus network | being checked | rebuilt from the paper |
| [Fleming, Dunn & Lowery 2020](../extras/fleming2020/README.md), cortex–basal ganglia network | being checked | the authors' own code, linked; controllers can drive it |
| [Nevado-Holgado et al. 2010](../plants/parkinsons/holgado2010/README.md), STN–GPe rate model | being checked | as Join et al. 2025 print it, together with their controller |
| [Detorakis et al. 2015](../plants/parkinsons/detorakis2015/README.md), STN–GPe neural field | being checked | together with its controller |
| [van Albada & Robinson 2009](../plants/parkinsons/vanalbada2009/README.md), mean-field model | being checked | its steady states and loop gains match the paper |

## Rewrites

| Piece | State | Notes |
| --- | --- | --- |
| [GPU version of the Kumaravelu network](../plants/parkinsons/kumaravelu2016/PARITY.md) | matches the original | against our own CPU version, not the paper: the same statistics over 16 seeds |
| [GPU rewrite of the Fleming network](../extras/fleming2020/twin/PARITY.md) | matches the original | against the authors' code, not the paper: the same statistics over 16 seeds in double precision, not in single |
| [The Fleming network with a controller](../extras/fleming2020/twin/PARITY.md), both on the GPU | matches the original | against the authors' code, with five control settings: all 19 measures chosen beforehand agree |

## Controllers

| Piece | State | Notes |
| --- | --- | --- |
| [Conventional controllers](../controllers/parkinsons/baselines/README.md): off, continuous, thresholds, proportional, proportional–integral | runs | general versions, without any paper's settings yet |
| [Fleming, Orłowski, Lowery & Chaillet 2020](../controllers/parkinsons/baselines/README.md), self-tuning | being checked | on the Fleming network |
| [Join et al. 2025](../controllers/parkinsons/baselines/README.md), model-free | being checked | on the Nevado-Holgado model |
| [Detorakis et al. 2015](../controllers/parkinsons/baselines/README.md), proportional field stimulation | being checked | on its own neural field |
| [Biswas & An 2024](../controllers/parkinsons/neuromorphic/README.md), leaky integrate-and-fire | being checked | on the Fleming network |
| [Grado et al. 2018](../controllers/parkinsons/adc/README.md), adaptive dual controller | being checked | on the van Albada model |
| [SEA-DBS](../controllers/parkinsons/rl/sea_dbs/README.md) (Ravivarapu et al.), reinforcement learning | runs | the structure only; never trained |
| Mehregan et al. 2024, reinforcement learning | planned | a person has to read the paper first |
| Nguyen et al. 2025, reinforcement learning | planned | a person has to read the paper first |

## Measures

| Piece | State | Notes |
| --- | --- | --- |
| [Beta amplitude readout](../adapters/README.md) (`beta_arv.py`) | results published | reproduces the values stored in the public PESD dataset to about 1e-4 |
| [Evoked-potential measures](../extras/fleming2020/README.md#dlep-panel-opri-et-al-2025) of Opri et al. 2025 | being checked | on the Fleming network |

Studies run on the GPU rewrite of the Fleming network have
[their own table](../extras/fleming2020/twin/studies/README.md).

## Open questions

Things to check, not findings.

- **Settings.** Papers that share a circuit may each run it with their own step length, signal and
  readout. Check these before training or comparing anything on it.
- **Actions.** For each learning controller, what exactly does the network output, and how does that
  become pulses?
- **Rewards.** Which constant policy, such as always on or always off, does each reward favour on our
  circuits? A learner that only finds that policy may still be doing what the reward asks.
- **Seeds.** How often does a result hold across seeds, rather than on one?
- **Thresholds.** Levels set from a run without stimulation may sit where the stimulated signal never
  returns. Check each circuit before using the default percentiles.

## Rules to know before you help

- **Clean room.** Anyone who has read the Fleming network's code, or the Kumaravelu authors' code or a
  port of it, can't write a from-the-paper version of that model or its notes
  ([AGENTS.md](../AGENTS.md#rules-that-protect-the-science), rule 3). A from-the-paper Fleming rebuild,
  if we ever do one, needs someone who has never opened `extras/fleming2020/`.
- **Used-up seeds.** We've explored with these, so they can't be used for a final result:

| Paper | Runs | Seeds |
| --- | --- | --- |
| Join et al. 2025 | Scenario 3 | 1000–1199 |
| Detorakis et al. 2015 | the nominal run and protocols B to E | 1000–1199 |
