# Tracker

What's done, what's next, and the open questions we check as we go. Paper facts live in each
paper's pawtrace spec (`.pawtrace/papers/<paper>/spec.yaml`, private), never here.

## Status

| Piece | State |
| --- | --- |
| Repo scaffold, pawtrace project, paper rights | done |
| Ravivarapu intake (arXiv 2507.06326) | spec done: 101 items, 7 open questions; the item breakdown is held until the authors have seen it |
| Nguyen intake | 75 candidate items from the group's code and follow-up paper (where they differ is held until the authors have seen it); waiting on a maintainer's review against ISCAS |
| Mehregan intake | waiting on a maintainer's answers to a short interview |
| Kumaravelu 2016 plant (clean-room, from the manuscript) | paper-only rebuild in `plants/parkinsons/kumaravelu2016/`, with NumPy, numba and JAX/GPU backends held to one another (`PARITY.md`: the pre-registered multi-seed check passes in float64 and float32, and float32 its held-out check); the maintainers ruled on its judgment calls (Dec 20-21 2026). Results against the paper's figures are held until the authors have seen them |
| Kumaravelu 2016 model, run privately (the authors' model through a private port we never publish; numbers only, see `LICENSES.md`) | runs: the baselines and SEA-DBS pair with it and run end to end (smoke, Dec 7 2026); open gaps below. Next on it: Zhu et al. 2021's supervisory RBF controller (not started) |
| Fleming 2020 circuit (the authors' GPL-3.0 code, linked, `extras/fleming2020/`) | in progress |
| Fleming 2020 circuit as a closed-loop `Plant` (`extras/fleming2020/plant.py`, patch 0003) | done: amplitude control every 20 ms over a pipe to the authors' script, bounded memory (~1.1 GB at 130 s), cortical drive high/low; smoke on the real model passed (seed 0) |
| Fleming, Orłowski, Lowery & Chaillet 2020 self-tuning controller (Table 2) | spec, ledger and audit done (clean room, 69 items, 8 questions for the maintainers); controller `controllers/parkinsons/baselines/self_tuning.py` and scenario runner `adapters/scenarios/fleming2020_selftuning.py` done with mock-plant tests; closed-loop plant `extras/fleming2020/plant.py` done; Table 2 runs (12 x 130 s, seed 0) running, results in a follow-up |
| Biswas & An 2024 neuromorphic LIF controllers (arXiv 2407.17756) | spec, ledger and audit done (42 items; questions for the authors wait for them); on-off and dual LIF controllers `controllers/parkinsons/neuromorphic/lif.py`, comparison runner `adapters/scenarios/biswas2024.py`, beta ARV readout `adapters/beta_arv.py` (reproduces the PESD dataset's ARV to about 1e-4), PESD loader `adapters/datasets/pesd.py`; panels `onoff-lif`, `dual-lif` (results held until the authors have seen them) and `pesd-beta-arv` (passes) |
| Join, Orłowski, Chaillet, Lowery, Mounier & Fliess 2026 model-free iP controller on the Holgado STN-GPe rate model (HAL hal-05551494, CC BY) | paper-only stage frozen (tag `join2026-paper-only-first-pass`): plant `plants/parkinsons/holgado2010/`, controller `controllers/parkinsons/baselines/model_free_ip.py`, readout `adapters/beta_p2p.py`, panels `adapters/join2026_panels.py`. Results are held until the authors have seen them. Figure comparisons wait for a maintainer review |
| Other controllers on the Fleming circuit | not started: baselines and SEA-DBS can now pair with `FlemingPlant` |
| Adapter interfaces, mock plant (a test double), baselines, SEA-DBS skeleton | done: `adapters/`, `plants/mock/`, `controllers/parkinsons/baselines/`, `controllers/parkinsons/rl/sea_dbs/` (skeleton, no training) |
| Detorakis 2015 delayed neural field STN-GPe plant + proportional controller (`plants/parkinsons/detorakis2015/`, `FieldProportional`) | paper-only stage frozen (tag `pawtrace/detorakis2015/paper-only/best-effort` in .pawtrace); code stage frozen as `pawtrace/detorakis2015/code/informed` and `code/as-run` (paper + gap-fills from the authors' code, commit 178b784). Results are held until the authors have seen them |
| van Albada 2009 mean-field plant (clean-room, from the arXiv postings) | built: fixed points and gains match Paper I/II; the spectral comparison is held until the authors have seen it; 16 derived Table 2 values wait on a maintainer's check against the journal table |
| Grado 2018 Bayesian adaptive dual controller | built: inner loop, GP-LCB, Nelder-Mead and DIRECT (`controllers/parkinsons/adc/`). First full runs done (dec 8); results are held until the authors have seen them. The plant state waits on a maintainer review |
| Baseline paper presets, Mehregan and Nguyen controllers, RL training | not started (presets come from each paper's spec; training waits on a real plant) |

## Rules carried forward

- **A clean-room Fleming 2020 rebuild, if we ever do one,** must be written by an agent that has
  never read Fleming's code: a fresh agent whose brief lists the code (and `extras/fleming2020/`)
  as off-limits, working only from the papers and `.pawtrace/papers/fleming2020/`. That's why notes about
  the code stay out of the paper-side spec and ledger.

- **The private Kumaravelu port and the clean-room rebuild stay apart.** Any agent that has
  worked on or read the private port (its code, its adapter, its run scripts) never writes
  clean-room plant code (`plants/parkinsons/kumaravelu2016/`) or the `kumaravelu2016` spec and
  ledger, the same as for the authors' code. Results from the private route are published as
  numbers only, credited to Kumaravelu, Brocker & Grill 2016 (ModelDB 206232).

## Kumaravelu 2016, private route: open gaps

- **MATLAB parity not re-run.** The port's comparisons against the authors' MATLAB model need a
  MATLAB bridge we don't have here yet. Its DBS current still matches a MATLAB export, and its
  initial-condition draws still load, but spike-train parity hasn't been re-checked since the
  port's config and result types were rebuilt inside it.
- **Signal readout is a testbed convention.** The plant reports GPi beta power (13-35 Hz,
  multitaper over a trailing 1 s window, sampled every 2 ms) and GPi rate. Each paper's own
  readout (window, estimator, scale) comes from its spec before any run that counts, e.g.
  SEA-DBS's `obs.psd_method`, still missing. With the 1 s default window, a 60 ms SEA-DBS
  episode barely moves the signal (smoke: on throughout the evaluation episode, GPi beta power
  within 3% of a no-stimulation run on another seed), so SEA-DBS needs its own readout before any training that counts.
- **Drives that restart each step:** the model's SMC drive (thalamic Error Index) and its
  one-off cortical pulse are rebuilt from t = 0 on every integrate call, so the testbed refuses
  them until they keep their phase across steps.
- **DBS units:** amplitude is in the model's own current units (300 at 0.3 ms by default);
  no conversion to physical units yet.
- **Cost.** Stepped running takes about 8 s of wall time per simulated second on one core
  with the machine quiet and about 24 s with it loaded (Dec 7 smoke); the 1 s no-stimulation
  warmup at each reset is one long segment and costs about 3 s. How the stepped time splits
  between per-step integrator overhead and the 500 Hz signal readout isn't profiled yet;
  long trainings (SEA-DBS's 150 episodes per seed) need that first.
- **First published numbers need a maintainer's ok**, like any push of substantive results here.

## Open questions and hypotheses

Hypotheses to check against the specs, not findings. Each one is settled by a spec item, a
test, or a run, and then moved to the paper's ledger.

- **Plant settings per paper.** Each RL paper may run the 2016 plant with its own settings
  (step length, signal, spectral readout). Check each paper's reported plant behaviour from its
  spec against our plant before training anything on it.
- **Action heads.** For each controller, confirm from the spec exactly what the network outputs
  and how that becomes pulses before building it; whether the stated head trains as written is
  an open question to test early, on small runs.
- **Reward optima.** For each reward, work out on our plant which constant policy (e.g. always
  on, always off) it rewards most. A learner that only finds that policy may still be doing what
  the reward asks.
- **Seeds.** Report pass rates across seeds rather than one seed, and reserve held-out seeds
  for final runs (pawtrace preregistration).
- **One energy measure for every controller.** Sum of I²·PW per second over the pulses actually
  delivered, so baselines and RL controllers compare on the same scale.
- **Calibrated bands.** Thresholds calibrated from no-stimulation percentiles may sit where the
  stimulated biomarker never returns: on the mock plant, a 25th-75th percentile dual-threshold
  band lies above every stimulated level, so amplitude mode only ramps down. Check each plant
  before using the default percentiles, and prefer a paper's own preset when its spec has one.
- **Detorakis 2015 loop delay.** Held until the authors have seen it.
- **SEA-DBS gaps outside the spec.** Building the skeleton turned up three details the spec
  doesn't list yet: the order of the three gradient steps in an update, the form of a_t the
  predictive model takes, and where the action enters the critic
  (`controllers/parkinsons/rl/sea_dbs/README.md` § Gaps found). Candidates for spec items or ledger
  questions.
- **Join 2026 striatal sign.** Held until the authors have seen it.

## Exploratory seed sweeps

Pass rates across seeds, run to see how much a single-seed verdict says. These seeds are burned:
**never reserve them for a preregistration or use them to judge an adoption.** Each sweep reran
the frozen code (which reproduces the frozen records exactly), so it adds run records, not a new
snapshot. Wilson 95% intervals.

| Paper, panels | Seeds | Config | Result |
| --- | --- | --- | --- |
| Join 2026, `join-s3` | 1000-1199 | `adopted` (= `paper_only`) | held until the authors have seen it |
| Join 2026, `join-s3` | 1000-1199 | `alt_estimator_algebraic` (Eq. 2 as an 800 ms window; a labelled sensitivity, not adopted) | held until the authors have seen it |
| Detorakis 2015 paper-only best effort, `nominal`, `protB`-`protE` | 1000-1199 | `adopted` (= `paper_only`) | held until the authors have seen it |

### Join 2026 Scenario 3: every reading across seeds

Held until the authors have seen it.
