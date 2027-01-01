# Popovych & Tass 2019: STN and GPe cells that burst together

> **in progress. a difference here may well be ours, not the paper's.**

**Status: being checked.** We've scored the network without stimulation, twice, [below](#where-it-stands). The runs the paper is
mostly about, with stimulation, are on hold: none has been run, so nothing here says how well its controllers work.

200 STN and 200 GPe spiking cells on two rings, after Terman, Rubin, Yew & Wilson (2002). Left alone, the STN cells burst together
at about 10 Hz, and the paper's controllers try to pull them apart. We wrote this from the paper and its supplement only
(Popovych & Tass 2019, Sci Rep 9:[10585](https://doi.org/10.1038/s41598-019-47036-4), CC BY 4.0), and haven't looked for or opened any
code for it.

- `params.py`: Table S1, the coupling, the LFP filter, the pulse (Eq. 7) and our numerics
- `model.py`: `Network`, Eq. 1 to 4 and 6: a compiled Runge-Kutta step, and a plain NumPy version the tests hold it to
- `analysis.py`: burst phases, the order parameter R (Eq. 5), turns round the ring, LFP period and burst lengths
- `controlled.py`: `Popovych2019Plant`, the shared `Plant` interface
- `wave-free-networks.json`: [which networks we use](#the-wave-free-networks), and why each other one was left out
- [`adapters/popovych2019_panels.py`](../../../adapters/popovych2019_panels.py): the paper's conditions

Its four controllers are one class: [controllers/parkinsons/popovych2019](../../../controllers/parkinsons/popovych2019/README.md).
One simulated second takes about 4 s on one CPU thread of a busy machine.

```bash
uv run pytest -q plants/parkinsons/popovych2019 tests/test_popovych2019_controller.py tests/test_popovych2019_panels.py
```

## Where it stands

Three checks on the network without stimulation, written down with their limits before the first run. Two compare with numbers
printed in the text, none with a plot. The limits are ours. R says how closely the STN cells burst together: 1 is all at once, near 0 is
no order. Each run simulates three networks for 500 s, and the checks read the last 150 s.

| Check | Paper | First run, networks not picked | Second run, wave-free networks |
| --- | --- | --- | --- |
| mean R, within 0.05 | about 0.8 | **0.65, fails** | 0.83, passes |
| LFP period, within 3 ms | about 103 ms | 102.5 ms, passes | 102.5 ms, passes |
| time in which at least 95% of the cells have a burst phase, at least 95% | our own check | 99.9%, passes | 99.96%, passes |
| **Passed** | | **2 of 3** | **3 of 3** |

| First run | R | Second run | R |
| --- | --- | --- | --- |
| network 301 | 0.76 | network 314 | 0.81 |
| network 302 | 0.78 | network 319 | 0.86 |
| network 303 | 0.40 | network 322 | 0.81 |

**Read the two runs together.** The second one says that without a wave, our network bursts together about as much as the paper's
text says. It doesn't say that it does so from any start.

- **Why the first run failed.** In network 303 the bursts travel round the ring as a wave, two full turns of it, to the end of the
  run. Neighbours still fire almost together, but the ring as a whole doesn't, so R stays low.
- **What we changed.** Only which networks we use. We chose the rule below after seeing the first run and before any other scored one. The
  checks, limits and settings stayed the same.
- **It makes the first check easier to pass.** R is higher without a wave, and we knew that by then: the wave-free networks we had
  already seen averaged about 0.78.
- **The period check says little.** A short trial run had already shown about 102 ms. We read the period from the raw LFP, because the
  filter is tuned to the paper's 103 ms.
- **Our spin-up may be too short.** By a rule we wrote before the first run, network 301 was still climbing after 300 s. Looking at the
  whole run, its R wanders up and down instead. None of the second run's networks was still climbing.

An AI agent that hadn't worked on this code also wrote a second simulator from the paper. From the same start, both give the same 5,161 spikes
over 0.6 s, each within one time step.

To repeat the second run (about 2 hours of CPU time; `RL_DBS_WORKERS` sets how many networks run at once). For the first
run, leave out `networks_file` and use seed 301:

```bash
RL_DBS_WORKERS=3 uv run python -c "
from adapters import popovych2019_panels as p
if __name__ == '__main__':
    config = dict(spinup_s=300.0, t_stim_s=20.0, t_from_s=50.0, t_end_s=200.0, min_silence_ms=30.0, ramp_at='start', networks=3,
                  ramps=4, networks_file='wave-free-networks.json', conditions=[dict(name='nostim', signal='constant', K=0.0)])
    t = p.conditions(config, seed=311)['features']
    print(*zip(t['x'], t['y']), sep='\n')"
```

## The wave-free networks

Most of our random starts end in a wave: 9 of 12 in a count made for this question (seeds 10 to 21, 100 s each), and 9 of 12 again when we
chose the networks. We didn't find a starting state in the paper, so ours is a guess, and another one may give fewer waves. The
paper stimulates a synchronized network, so we use networks without a wave:

1. Candidates are network seeds 311, 312, 313 and so on, in order, each run for 300 s without stimulation.
2. A network counts as wave-free if the burst phase makes no turn round the ring at every whole second from 60 to 10 s before the end of
   that run, with a phase for all 200 STN cells. Nobody looks at R until the networks are fixed.
3. The first three wave-free ones are used for every condition. If 24 candidates don't give three, we stop.

It kept **314, 319 and 322** and left out nine: 311 to 313, 315 to 318, 320 and 321. [`wave-free-networks.json`](wave-free-networks.json) has the
number of turns of every candidate at every second. Seeds 323 to 325 were already running when the third was found; they're
listed but not counted. All three had waves.

The choice holds for the paper's coupling and our settings only: another coupling needs its own list, and
`wave-free-synchronized.json` is the one for [Popovych, Lysyansky & Tass 2017](../popovych2017/README.md). `wave-free-strong.json` is
the same list for [the other 2017 paper](../popovych2017pulsatile/README.md). This made ours, in about 5
hours of CPU time. For other settings, add them as JSON, such as `--network '{"g_gs": 1.34}'`. It won't overwrite a file, and the
conditions find a list by its name once it's in this folder.

```bash
RL_DBS_WORKERS=4 uv run python -m adapters.popovych2019_panels my-networks.json \
  --first 311 --tries 24 --need 3 --spinup-s 300 --min-silence-ms 30
```

## As a plant

- One step is one pulse period, 1/130 s: the paper reads the pulse's size once, at its onset.
- `amplitude` is the paper's A(t_n) in pA/um2: the size of the long recharge phase. The first phase
  is ten times larger with the opposite sign. It can be negative, because the feedback signal
  oscillates around zero; the pulse then flips. `on` switches it. Frequency and pulse width are
  fixed by the configuration.
- Signals, at 13 kHz: `stn_lfp_filtered` (the paper's x) and `stn_lfp`. `plant.spikes()` gives
  every spike since the reset.
- `PlantConfig(spinup_s=300.0)` runs the network that long before time 0. The default is 0: a fresh, unsynchronized start.
- `NetworkParams` changes the coupling, the wiring, the size and the time scale; `PulseShape` the
  gap, the phase ratio, the pulse width and the rate; `stim_profile` how strongly each STN cell is
  driven. `Network.advance` also takes any waveform, pulsed or smooth.

## What we couldn't find in the paper, and what we chose

| Open | Ours |
| --- | --- |
| integration method and step | fixed-step RK4 at 1/65 ms, which puts the 130 Hz period (500 steps), the 0.2 ms pulse (13) and whole-millisecond gaps and delays exactly on the grid |
| starting state | v uniform in [-70, -50] mV, gates at their steady state, calcium and synapses at 0; then 300 s without stimulation, and only [wave-free networks](#the-wave-free-networks) |
| how many networks, and whether each run draws new cells | three networks, each with four ramp times: 12 runs per condition, in the paper's range of 10 to 20. Without stimulation there's nothing to ramp, so three runs |
| how long the averages are | from 50 to 200 s; to 500 s for LFP burst lengths |
| what counts as a spike and a burst | an upward crossing of 0 mV; a burst starts after 30 ms of silence. 25 and 40 ms give the same R without stimulation |
| a cell's phase after its last burst | it has none; R averages over the cells that have one |
| when a switch takes effect | at the next pulse; a pulse in flight finishes, so every pulse stays charge balanced |
| whether the ramp restarts each time adaptive stimulation switches on | no, K ramps up once. `ramp_at="every_onset"` is the other reading |
| which local maxima of the filtered LFP switch adaptive stimulation | all of them, small bumps within a cycle included. One peak per cycle isn't built; it could change how long stimulation stays on |

## You could help by

- telling us where one of these settings is given, if we missed it
- trying another starting state, and counting how often a wave forms
- running it and comparing your R with ours
