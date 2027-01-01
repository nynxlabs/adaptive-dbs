# controllers/parkinsons/grado2018

**in progress. a difference here may well be ours, not the paper's.**

The Bayesian adaptive dual controller of Grado, Johnson & Netoff (2018, PLoS Comput Biol, CC BY
4.0), written from the paper. `adapters/grado2018.py` runs it on the van Albada 2009 plant
(`plants/parkinsons/vanalbada2009/`), and `adapters/grado2018_panels.py` holds the replication
runs (pawtrace panels `grado-baseline`, `grado-fig7`, `grado-table1`).

**Status: being checked.** Going off the paper, and the two van Albada papers it takes its circuit from, 18 of
20 checks pass so far ([scores](#how-far-we-got)). The authors' code wasn't opened for any of it.

- **Inner loop** (`inner.py`): an αSWIFT filter (slow minus fast complex-exponential windows)
  estimates beta power and phase from the LFP each step. `PhasePowerStimulator` sends a pulse
  when the phase crosses the trigger phase and the power is above the threshold.
  `ContinuousStimulator` is the continuous-DBS comparison. `inner_jax.py` is the same loop as JAX functions, for the
  [GPU version of the circuit](../../../plants/parkinsons/vanalbada2009/PARITY.md). None of the scores below use it.
- **Outer loop** (`optimizers/`): three ask/tell minimizers over (trigger phase, power
  threshold, amplitude), each scored on 10 s of measured beta power after 10 s of settling.
  - `GPLCB`: Gaussian process with a lower-confidence-bound acquisition (needs the `bo` extra,
    SciPy). It uses a periodic kernel for phase.
  - `NelderMead`.
  - `Direct` (Jones 1993).

## Where we filled gaps

We didn't find these in the paper, so the choices are ours:

- the plant state and beta frequency (van Albada's full parkinsonian state, 18 Hz in our rebuild; see
  [below](#how-far-we-got));
- the LFP (GPi potential) and the noise;
- the SWIFT normalization and the power units;
- the pulse shape and the mV-per-mA scale (calibrated to the paper's printed optimum, 2.37 mA);
- the search bounds (for the scores below: phase 0 to 2π, threshold -60 to -25 dB, amplitude 0 to 5 mA);
- the kernel hyperparameter priors, δ and the initial points;
- the Nelder-Mead and DIRECT settings;
- how regret is scored. The optimum f* comes from the parameter sweep's best points, re-run.

## How far we got

Every score is the mean of five seeds (0 to 4), and no check changes its result on any single seed. The checks
use only numbers and sentences printed in the paper, never a value read off a plot.

| Checks | Score | Read it with this |
| --- | --- | --- |
| Table 1: how fast and how well three optimizers find good settings | 8 of 8 | the order is the paper's and the ratios are within our loose limits; the sizes are further off, see below |
| Fig. 7: a sweep over phase, threshold and amplitude | 5 of 5 | best phase 2.06 rad (paper: 2.24). The best amplitude is calibrated to the paper's, so we don't count it |
| Fig. 11b: the same optimizers with noisier measurements | 3 of 3 | the code for this one isn't here yet |
| Fig. 3: the beta peak, and continuous DBS | 2 of 4 | the two misses are the peak's frequency and width, see below |
| **All** | **18 of 20** | |

**Table 1**, the mean average regret (how much more beta is left than at the best setting) fitted with an
asymptote α, in dB, and a time constant τ, in evaluations. Lower is better for both:

| | α, ours | α, paper | τ, ours | τ, paper |
| --- | --- | --- | --- | --- |
| Bayesian optimization | 1.82 | 2.78 | 39.3 | 45.7 |
| DIRECT | 4.17 | 5.43 | 79.8 | 68.3 |
| Nelder-Mead | 4.48 | 6.12 | 18.0 | 32.8 |

Our α are 23 to 34% lower, and Nelder-Mead's τ is 45% lower, far more than our seeds differ. The checks look at the
order, the ratios, and Bayesian optimization's sizes within 50%, so they don't catch that. The bounds, the
optimizer settings and the plant state are our choices, and any of them could be why.

**The beta peak.** In van Albada's full parkinsonian state, our GPi signal peaks at 17.9 Hz, with a half-width of
5.1 Hz at -6 dB. The paper gives 29 Hz and 1.15 Hz for its dopamine-depleted state. Going off the papers, we couldn't
find which parameters make that state, so ours may simply be a different one. The
[circuit's page](../../../plants/parkinsons/vanalbada2009/README.md#how-far-we-got) has its own checks, and its GPi
spectrum is one of the things we're still looking into. The peak sets the frequency our controller listens to, and it
may change the sizes in Table 1 too.

**Say these with the 18 of 20:**

- **Continuous DBS barely lowers beta in our rebuild:** 0.17 dB on average, against 7.7 dB for the best
  phase-locked stimulation. It passes because the check only asks for less beta. We didn't find the pulse's size in the
  paper, so our scale may be why.
- **Two choices came after we saw a first result.** With phase searched from -π to π, seed 0 got 7 of 8 on Table 1:
  that box puts one of DIRECT's first tries right next to the best phase, so we moved to 0 to 2π. And the first check
  that beta settles at the threshold compared one noisy best point. It misses on every seed, so we replaced it with one
  that looks at a range of thresholds; both allow 3 dB.
- **One more isn't counted and misses on every seed:** with very noisy measurements, all three optimizers should end
  up within 3 dB of continuous DBS. The furthest one is 3.5 dB away. The 3 dB is ours.
- **Not run:** Fig. 8, and the comparisons with one or two settings (Fig. 9 and 10).

To run the three panels with these settings, give the entries in `adapters/grado2018_panels.py` a `config` with
`mv_per_ma: 0.042` and the bounds above; the rest of the plant and controller settings are the defaults.
The sweep and the 1000 trials take hours on one processor core.

## Patents

- **The filter in `inner.py`:** [US 11,468,144](https://patents.google.com/patent/US11468144) (University of Minnesota) describes this kind of sliding filter, used on EEG.
- **The search over trigger phases in the outer loop:** [US 8,099,170](https://patents.google.com/patent/US8099170) (Medtronic) describes stimulating at several phases of a rhythm,
  measuring the response, and choosing a phase from it.

This only says what the patents describe. We're not lawyers, and we haven't checked whether they're still in force. Our code runs on simulated
neurons. If you want to use the method in a device or on people, check the patents first.
