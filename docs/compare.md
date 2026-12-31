# Compare your work with ours

Three ways in, depending on what you have. Each has a short example that runs on a laptop in
seconds, with no GPU and no data to download.

| You have | Start from |
| --- | --- |
| a controller | [examples/your_controller.py](../examples/your_controller.py): run it next to ours, on the same plant and seeds |
| a simulated circuit (a plant) | [examples/your_plant.py](../examples/your_plant.py): run our controllers on it |
| only traces, or only a table of numbers | [examples/your_traces.py](../examples/your_traces.py) or [a template to fill in](../examples/results/my_numbers.json): no shared code needed |

## Set up

You need [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/nynxlabs/adaptive-dbs.git
cd adaptive-dbs
uv sync
```

(`uv sync` includes the tests and PyTorch. This page needs neither: set `UV_NO_DEV=1` in your shell
first for a smaller install. Skip `--all-groups` unless you want the GPU packages too.)

## You have a controller

```bash
uv run python examples/your_controller.py
```

Replace the `HoldOn` class with yours. A controller says what it reads, what it sets and how often
it acts (`needs`), and has `reset(seed)` and `act(observation)`. The [adapter](../adapters/README.md)
refuses a plant that can't give it that, and lists why.

The default plant is a toy that models nothing. It's there to get your code running. For real
circuits:

- `--plant kumaravelu2016` runs the same comparison on our rebuild of the Kumaravelu, Brocker &
  Grill (2016) cortex-basal ganglia-thalamus network
  ([its README](../plants/parkinsons/kumaravelu2016/README.md)). It takes a few minutes on a laptop.
- The Fleming, Dunn & Lowery (2020) network needs Linux, the NEURON simulator and patience:
  [extras/fleming2020](../extras/fleming2020/README.md).

## You have a plant

```bash
uv run python examples/your_plant.py
```

Wrap your simulator in a class with `capabilities`, `reset(seed)` and `step(duration_s, command)`,
as `YourPlant` does. It keeps its own clock, units and solver. If your signal has another name, pass
`signal_map={"name the controller uses": "name in your plant"}` to `Adapter`.

Our controllers are in `controllers/parkinsons/`, one folder per paper. Threshold and PI rules can take
their levels from your plant's own no-stimulation run (`calibrate`), so they work in any units.

## You have only traces or numbers

**Traces.** Put them in CSV files and score them with the same metrics we use:

```bash
uv run python examples/your_traces.py my_folder --controller "my controller" --plant "my plant" \
    --signal-units uV --amplitude-units mA --duration-s 30 --precision float64 --out mine.json
```

`uv run python examples/your_traces.py --help` lists the options, and the top of the file lists the
columns.

**A table.** Copy [examples/results/my_numbers.json](../examples/results/my_numbers.json) and fill
in the mean, standard deviation and number of runs. A table that gives a standard error has
SD = SE x sqrt(n).

## Compare two result files

```bash
uv run python -m adapters.results compare examples/results/my_numbers.json examples/results/mock_single_threshold.json
```

This reports B - A for every metric both files have, with a 95 % interval over seeds, and lists
every setting that differs between them. `--json FILE` also writes it as JSON. Reading it:

- **Independent runs** are the default (Welch's t interval). Use `--paired` when both files ran the
  same plant, plant config and seeds: differences are then taken seed by seed, which is usually
  much sharper. The command refuses to pair anything else, because seed 3 of your simulator has
  nothing to do with seed 3 of ours.
- **"No clear difference" doesn't mean equal.** The interval includes 0, so these runs don't show
  a difference. Look at how wide it is.
- **Many metrics, some false alarms.** Each interval stands on its own. Across 20 metrics with no
  real difference, about one will exclude 0 by chance.
- **It covers seeds only.** The interval doesn't cover the choice of plant, its settings or the
  readout. If the plants differ, you're comparing whole setups, not controllers.
- **Different units are never compared** (the text must match exactly), and two definitions that differ are marked with `*`. Get
  both sides onto one definition before drawing a conclusion.
- Energy depends on the plant's amplitude units, so compare it only on the same plant.

`examples/results/` holds the two small files used above: a template with made-up numbers, and one
of our controllers on the toy plant (a test holds it to the code beside it, so it names no commit).
To get our numbers on another plant or setting, run
`examples/your_controller.py` with your changes. It writes one file per controller.

## The result file

Plain JSON, one controller on one plant. `uv run python -m adapters.results check FILE.json` says
what's wrong with a file, if anything. Python: `result(...)`, `from_traces(...)`, `save`, `load` and
`compare` in [adapters/results.py](../adapters/results.py).

| Key | Holds |
| --- | --- |
| `format` | `"adaptive-dbs-results/1"` |
| `label` | a name for the comparison's heading |
| `controller` | `name`, and `config`: every setting someone needs to rerun it |
| `plant` | `name` and `config`, the same way |
| `protocol` | `duration_s` (seconds scored per run), and anything else that matters: control period, discarded start, warm-up |
| `code` | `name`, `version`, and the `commit` if there is one. For our code also whether tracked files were `modified` |
| `precision` | `"float64"`, `"float32"`, or `"unknown"` |
| `seeds` | the seeds, one per value below (leave out if you only have a mean and SD) |
| `metrics` | for each metric: `units`, `definition`, and either `values` (one per seed, in the order of `seeds`) or `mean`, `sd` (sample SD, dividing by n - 1) and `n` |

Undefined values are `null`, for example the mean amplitude of a run that never stimulated. A metric
with any `null` isn't compared, so nothing is dropped quietly. You can add other keys and other
metrics.

### Metric definitions

`from_traces` writes these ([adapters/metrics.py](../adapters/metrics.py)). Use the same names
for the same things. *Signal* is the biomarker the plant records.

| Metric | Units | Definition |
| --- | --- | --- |
| `biomarker_mean` | the signal's | mean of all its samples over the scored run |
| `suppression` | 1 | 1 - mean / mean without stimulation, on the same plant and seed |
| `time_on_fraction` | 1 | share of the run with stimulation on and frequency, amplitude and width above 0 |
| `mean_frequency_hz`, `mean_amplitude`, `mean_pulse_width_ms` | Hz, the plant's, ms | time-weighted mean while stimulation is on |
| `pulse_rate_hz` | 1/s | delivered pulses / length of the run |
| `energy_per_s` | `(amplitude units)^2*ms/s`, e.g. `(mA)^2*ms/s` | sum of amplitude^2 x pulse width over delivered pulses / length of the run |

## Before you report a difference

- Choose the metric, the seeds and the settings before you look at the results, and say so.
- Tune your controller and ours with the same care, on seeds you don't report. The examples set each
  threshold from a no-stimulation run on the scored seed, the way a device is calibrated to its
  patient. That's part of the method: do the same for both sides, and say so.
- Report what didn't work, and every metric you computed.
- The toy plant models nothing. Never report a result on it as a finding.
- Cite the papers behind the pieces you used ([LICENSES.md](../LICENSES.md)) along with this
  repository ([CITATION.cff](../CITATION.cff)).

Something in the way? [Open an issue](https://github.com/nynxlabs/adaptive-dbs/issues).
