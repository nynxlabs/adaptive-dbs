# Studies on the twin

Questions answered on the twin rather than on NEURON. Until step (c) against NEURON passes
(PARITY.md), each result is provisional; where NEURON numbers exist we put them side by side.

**Precision.** Since dec 17 2026 the study runners default to `f64+cableds` (the double-single
cable, `PARITY.md` § Double-single cable); `--dtype f64` gives float64. Every run records its
precision, and each study keeps one float64 spot check (a few seeds in float64 beside the run,
reported only). Everything below dated before dec 17 ran in float64 (or float32 where it says so),
except the 16-seed gap sweep, which ran in `f64+cableds` by its pre-registration.

Both studies below ran before the dec 11 fix (ledger `port.no_membrane_noise_after_restore`): the
twin still applied membrane noise after the steady state, which the authors' code as run doesn't.
Their numbers are kept as run; the Table 2 rerun uses the fixed twin.

## Drive levels (scenario 2's low drive), dec 11 2026

`drive_levels.py`, float64: 8 seeds (steady states with keys 1000-1007, 6 s at the script's 0.245 nA),
then the bias set from the steady state on, DBS off, 5 s. LFP spectrum: Welch, 1 s Hann segments,
50 % overlap (the plant side's method). Rate: cortical soma spikes at the NetCon threshold (10 mV),
mean over the 5 s. NEURON column: the plant side's calibration (`extras/fleming2020/README.md`
§ Drive levels on the selftuning branch; seed 0, 2.02 s, rate counted as -20 mV crossings of the
2 kHz samples).

| Bias (nA) | Twin: peak of the seed-mean spectrum, 8-40 Hz | Seeds peaking at 13-15 Hz | Twin rate (spikes/s) | NEURON peak | NEURON rate |
|---|---|---|---|---|---|
| 0.204 | 8 Hz (5-6 Hz overall) | 0/8 | 0.7 | silent at 0.205 | 0 at 0.205 |
| 0.209 | 8 Hz (5 Hz overall) | 0/8 | 4.9 | | |
| 0.210 | 13 Hz | 2/8 | 6.1 | | |
| 0.211 | 14 Hz (7 Hz overall) | 3/8 | 7.1 | | |
| 0.212 | 14 Hz (5 Hz overall) | 2/8 | 8.0 | | |
| 0.213 | 15 Hz | 5/8 | 8.9 | | |
| 0.215 | 15 Hz | 8/8 | 10.5 | 10-11 Hz | 10.4 |
| 0.216 | 16 Hz | 1/8 | 11.4 | | |
| 0.217 | 16 Hz | 0/8 | 12.3 | | |
| 0.218 | 16 Hz | 0/8 | 13.2 | 16 Hz | 13.0-13.4 |
| 0.220 | 17 Hz | 0/8 | 14.9 | 16-17 Hz | 15.1 |
| 0.225 | 20 Hz | 0/8 | 19.0 | 20 Hz | 17.3-19.2 |
| 0.245 | 26 Hz | 0/8 | 32.1 | 26 Hz | 32.7-33.1 |

- **The twin agrees with NEURON's calibration** on the rate at every shared bias (within 0.3 spikes/s
  at 0.215-0.220, inside NEURON's own two readings at 0.225 and 0.245) and on the peak at 0.218,
  0.220, 0.225 and 0.245. At 0.215 NEURON's single 2 s spectrum read 10-11 Hz where all 8 twin seeds
  read 15 Hz; one seed over 2 s is noisy near the cortex's threshold, so this needs NEURON seeds to
  settle.
- **A 14 Hz peak needs about 0.211-0.212 nA on the twin.** The beta-band peak
  slides from 26 Hz down to 15 Hz between 0.245 and 0.213 nA and stays consistent across seeds down
  to there; below, the rhythm breaks up (cortex at 7-8 spikes/s, low-frequency power dominates the
  spectrum, and only 2-3 of 8 seeds peak at 13-15 Hz).
- Interpolated, not simulated: 14 spikes/s between 0.218 (13.2) and 0.220 (14.9) is about 0.2195 nA.

## Scenario 2 against NEURON's Table 2 logs, dec 11 2026

`selftuning.py run --scenarios s2 --low 0.218 --seeds 8 --duration-s 64.3` (float32, 8 seeds, low
drive 0.218 nA as Table 2 ran it, the selftuning branch's own controllers and scenario; first run as `selftuning_s2.py`, which `selftuning.py` replaced with
bitwise the same traces), scored by `compare_table2.py --scenarios s2` against the NEURON Table 2 run's
partial logs (seed 0, read-only, stopped by the maintainers' call at ~70 s) over the window both cover,
0-64.3 s. NEURON gives one value; the twin gives one per seed.

The per-controller values are held until the paper's authors have seen them.

Full per-segment rows: `compare_table2.py` output (`runs/s2-vs-table2/compare.json`).

- The closed loop behaves alike: amplitudes, powers and the controlled ARV in each segment sit
  inside or at the edge of the twin's seed range, for all three controllers.
- Not a pre-registered test, and float32; the window is half of Table 2's 130 s.

## Table 2 rerun plan (agreed dec 11 2026; sealed until step (c) has a verdict)

The paper-only score of the self-tuning paper's Table 2, frozen first pass
(`pawtrace/fleming2020selftuning/paper-only/first-pass`). The controllers and scenarios come from
the paper-only `feature/fleming2020-selftuning` checkout, and its commit is recorded in every
chunk's `table.json`. `selftuning.py` refuses a code-stage checkout.

**Runs.** `table2_queue.sh` runs float32 in one GPU job, in 2-seed chunks.
- Seeds 0-15. Each seed has its own steady state (key 1000 + s) and no membrane noise after it.
- Scenarios 1-3 with Table 2's controllers, 130 s, scenario 2's low drive 0.218 nA (the ledger
  default).
- The scenario 2 low-drive study: 0.212 and 0.2195 nA on seeds 0-3, all four controllers.

**Sealed** (the maintainers' rule, dec 11). The runs are stored, but nothing is scored until step (c)
(PARITY.md) has its verdict: no MSE or power tables, and no comparison with the paper or the NEURON
logs. The output folders carry a `SEALED` file. `selftuning.py summary` and `compare_table2.py`
refuse a sealed folder unless `--unseal` is given a `stats.py compare --json` verdict that is a
16-seed pass at the precision the chunks ran in.
- **(c) passes in float32:** unseal and score.
- **float32 fails but float64 passes:** discard these runs and rerun in float64.
- **(c) fails outright:** discard, fix the twin, rerun.

**Dec 12: float64.** Step (c) passed in float64 and failed in float32 (CL A and CL P;
PARITY.md § Results). The float32 job had finished seeds 0-9 when it was stopped. Those runs were
never scored and are set aside in `runs/table2-f32-discarded-dec12`. The same plan now runs in
float64. A 2-seed chunk took ~78 min in float32 and ~8 h in float64 (measured: 10 simulated s per
~2,140 s wall at 24 copies, 112 simulated ms/s). float64 gains throughput with batch size (PARITY.md
§ Speed), so after the first 2-seed chunk it runs seeds 2-9 and 10-15 as 8-seed chunks, and the
scenario 2 low-drive study as one 4-seed chunk (the maintainers' pick, dec 12).

**Scoring after unsealing.** Table 2's own scoring:
- every 20 ms step of 130 s;
- relative signed MSE as % of the same seed's DBS-off run (scenario 3 against scenario 1's);
- pulse power Z(t) I^2 f PW.

We report the mean, sd and range over the 16 seeds next to the paper's printed Table 2. Against
NEURON's partial Table 2 logs (seed 0) the windows are 0-52.6 s (scenarios 1 and 3) and 0-70.4 s
(scenario 2).

## Table 2 rerun results (float64, scored dec 14 2026)

Unsealed with the float64 step (c) verdict (`runs/verdict-c/f64.json`: pass, 16 seeds). 16 seeds,
130 s, Table 2's own scoring, paper-only checkout 85ccf33. Commands:
`selftuning.py summary --unseal ...` and `compare_table2.py --unseal ...`. Outputs are in
`runs/table2-f64/scores/`.

Held until the paper's authors have seen it.

## Exploratory re-scores (dec 14 2026)

Held until the paper's authors have seen it.

## Paper-only pass 2 (filed dec 15 2026)

Held until the paper's authors have seen it.

## Gap tests (pre-registered dec 15 2026)

Held until the paper's authors have seen it.

### Gap tests: re-score results (G1-G3, dec 15 2026)

Held until the paper's authors have seen it.

### Gap tests: rerun results (G4-G11, dec 16 2026)

Held until the paper's authors have seen it.

### Gap tests: the 16-seed sweep (pre-registered dec 17 2026)

Held until the paper's authors have seen it.

### Gap tests: the 16-seed sweep results (dec 18 2026)

Held until the paper's authors have seen it.

### Gap tests: the paper-only readings and how each is tested

Held until the paper's authors have seen it.

## Biswas & An 2024: gap tests (pre-registered dec 18 2026)

Held until the paper's authors have seen it.

### Biswas & An 2024: gap-test results (dec 19 2026)

Held until the paper's authors have seen it.

### Biswas & An 2024: questions for the authors (from the gap tests)

Held until the paper's authors have seen it.

## Biswas & An 2024: drive x ramp sensitivity map (pre-registered dec 19 2026)

Held until the paper's authors have seen it.
