# Essential tremor

Essential tremor makes hands, and sometimes the head or voice, shake at a steady rhythm. Deep brain
stimulation (DBS) can calm it, usually in a part of the thalamus called the VIM. An adaptive
controller can follow the tremor and time its pulses to it.

This page is just starting, with two circuits so far, and one table that stands in for a circuit. [The Parkinson's page](parkinsons.md) has more.

Everything here is simulation: this is research software, not a medical device.

## Environments, and what runs on each

An environment is a simulated brain circuit. The states mean the same as on
[the Parkinson's page](parkinsons.md#environments-and-what-runs-on-each).

### Duchet et al. 2021

The average activity of two areas, the VIM and the nRT (reticular nucleus) of the thalamus, fitted to
three patients. Small. The fitted settings come from an earlier paper by the same group.

- [The circuit](../plants/essential_tremor/duchet2021/README.md): **being checked**. That page has our
  scores so far. They're in progress: a difference there may well be ours, not the paper's.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Duchet et al. 2021](../controllers/essential_tremor/duchet2021/README.md) | one pulse per tremor cycle, timed by how much it should help | being checked |

### Weerasinghe et al. 2019

Thousands of simple oscillators that pull each other into step, which stands for the tremor. The paper turns
them into short formulas for what one pulse does to the tremor's strength and timing. Small. It stands for no
particular patient.

- [The circuit](../plants/essential_tremor/weerasinghe2019/README.md): **being checked**. Our first scores are on its page.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Weerasinghe et al. 2019](../controllers/essential_tremor/weerasinghe2019/README.md) | one pulse at a chosen point of each tremor cycle, and a hybrid that adds a fast train while the tremor is strong | runs |

### Tian et al. 2024, as a table

Not a brain circuit. The paper simulates a chain from the thalamus to the muscle, and lists how strong the
muscle signal is at 14 DBS frequencies. We look its output up in that list, which is enough to try the
controller. We haven't built the full chain.

- [The table](../plants/essential_tremor/tian2024_table/README.md): **runs**.

| Runs on it | What it does | State |
| --- | --- | --- |
| [Tian et al. 2024](../controllers/essential_tremor/tian2024/README.md) | turns the DBS frequency up or down until the muscle signal reaches a target | being checked |
