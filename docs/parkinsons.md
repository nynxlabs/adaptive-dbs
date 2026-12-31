# Parkinson's disease

This is where the hub starts. Parkinson's is the most common use of deep brain stimulation (DBS),
and it's what every published circuit and controller here is about so far.

Many people with Parkinson's have a strong rhythm of about 13 to 30 beats per second, called **beta**,
in a group of deep brain areas called the basal ganglia. It's linked to slowness and stiffness, and
DBS can weaken it. That's why many adaptive controllers read beta to decide when and how to
stimulate.

Everything here is simulation: this is research software, not a medical device.

## Circuits

| Circuit | What it simulates | Good to know |
| --- | --- | --- |
| [van Albada & Robinson 2009](../plants/parkinsons/vanalbada2009/README.md) | average activity of nine groups of cells | the easiest start: a short example runs in about a second |
| [Nevado-Holgado et al. 2010](../plants/parkinsons/holgado2010/README.md) | average activity of two areas, the STN and GPe | small |
| [Detorakis et al. 2015](../plants/parkinsons/detorakis2015/README.md) | the STN and GPe, spread out in space | small; stimulated with light instead of electric pulses |
| [Kumaravelu et al. 2016](../plants/parkinsons/kumaravelu2016/README.md) | single spiking cells, from cortex to thalamus | any controller that fits can drive it; has a GPU version |
| [Fleming, Dunn & Lowery 2020](../extras/fleming2020/README.md) | single spiking cells, with the fibers DBS acts on | controllers can change its strength only; slow, with a [GPU version](../extras/fleming2020/twin/README.md) |

The STN (subthalamic nucleus) and GPe (external globus pallidus) are two parts of the basal ganglia.

## Controllers

| Controller | How it decides | Runs on |
| --- | --- | --- |
| [Conventional](../controllers/parkinsons/baselines/README.md) | always on, on above a level, or in proportion to the signal | any circuit that fits |
| [Fleming, Orłowski, Lowery & Chaillet 2020](../controllers/parkinsons/baselines/README.md) | proportional, and tunes itself | Fleming |
| [Join et al. 2025](../controllers/parkinsons/baselines/README.md) | corrects its error without a model of the brain | Nevado-Holgado |
| [Detorakis et al. 2015](../controllers/parkinsons/baselines/README.md) | light in proportion to activity, at each point in space | Detorakis |
| [Biswas & An 2024](../controllers/parkinsons/neuromorphic/README.md) | a simple artificial neuron that fires when beta is high | Fleming |
| [Grado et al. 2018](../controllers/parkinsons/adc/README.md) | learns good settings by trying them | van Albada |
| [SEA-DBS](../controllers/parkinsons/rl/sea_dbs/README.md) | reinforcement learning | not trained yet |

[The tracker](tracker.md) says how far along each one is.
