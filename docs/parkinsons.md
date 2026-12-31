# Parkinson's disease

This is where the hub starts. Parkinson's is the most common use of deep brain stimulation (DBS),
and it's what every published circuit and controller here is about so far.

Many people with Parkinson's have a strong rhythm of about 13 to 30 beats per second, called **beta**,
in a group of deep brain areas called the basal ganglia. It's linked to slowness and stiffness, and
DBS can weaken it. That's why many adaptive controllers read beta to decide when and how to
stimulate.

Everything here is simulation: this is research software, not a medical device.

## Environments, and what runs on each

An environment is a simulated brain circuit. A controller reads its activity and decides how to
stimulate it. The easiest one to start with comes first. The STN (subthalamic nucleus) and GPe
(external globus pallidus) are two parts of the basal ganglia.

**Runs** means you can run it. **Being checked** means it runs, and we're comparing it with its
paper. [The tracker](tracker.md) has the details.

### van Albada & Robinson 2009

The average activity of nine groups of cells. A good first one:
[a short example](../plants/parkinsons/vanalbada2009/README.md#try-it) runs in about a second.

[The circuit](../plants/parkinsons/vanalbada2009/README.md): **being checked**.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Grado et al. 2018](../controllers/parkinsons/adc/README.md) | learns good settings by trying them | being checked |

### Nevado-Holgado et al. 2010

The average activity of two areas, the STN and GPe. Small.

[The circuit](../plants/parkinsons/holgado2010/README.md): **being checked**.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Join et al. 2025](../controllers/parkinsons/baselines/README.md) | corrects its error without a model of the brain | being checked |

### Detorakis et al. 2015

The STN and GPe, spread out in space. Small, and stimulated with light instead of electric pulses.

[The circuit](../plants/parkinsons/detorakis2015/README.md): **being checked**.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Detorakis et al. 2015](../controllers/parkinsons/baselines/README.md) | light in proportion to activity, at each point in space | being checked |

### Kumaravelu et al. 2016

Single spiking cells, from cortex to thalamus. It also has a
[GPU version](../plants/parkinsons/kumaravelu2016/PARITY.md).

[The circuit](../plants/parkinsons/kumaravelu2016/README.md): **being checked**.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Conventional controllers](../controllers/parkinsons/baselines/README.md) | always on, on above a level, or in proportion to the signal | runs |

No paper's own controller runs here yet. You can [try yours](compare.md).

### Fleming, Dunn & Lowery 2020

Single spiking cells, with the fibers DBS acts on. Controllers can change the strength of the
stimulation only. It's slow, so there's a [GPU version](../extras/fleming2020/twin/README.md) too.

[The circuit](../extras/fleming2020/README.md): **being checked**.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Fleming, Orłowski, Lowery & Chaillet 2020](../controllers/parkinsons/baselines/README.md) | stimulates in proportion to beta, and tunes itself | being checked |
| [Biswas & An 2024](../controllers/parkinsons/neuromorphic/README.md) | a simple artificial neuron that fires when beta is high | being checked |
| [Opri et al. 2025](../extras/fleming2020/README.md#dlep-panel-opri-et-al-2025) | not a controller: measures the brain's response to each pulse | being checked |

### Not on an environment yet

| Controller | What it does | State |
| --- | --- | --- |
| [SEA-DBS](../controllers/parkinsons/rl/sea_dbs/README.md) | reinforcement learning; only its structure is here, never trained | runs |
| Mehregan et al. 2024 | reinforcement learning | planned |
| Nguyen et al. 2025 | reinforcement learning | planned |
