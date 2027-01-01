# controllers/parkinsons/mohammed2020

> **in progress. a difference here may well be ours, not the paper's.**

**Parts of a controller, not one you can run yet.** They come from Mohammed, Bayford & Demosthenous, "A Framework for Adapting Deep Brain
Stimulation Using Parkinsonian State Estimates" (2020, Front Neurosci 14:499, CC BY 4.0, [doi](https://doi.org/10.3389/fnins.2020.00499)).
The paper estimates how parkinsonian a patient's brain signal looks, from 0 to 1, out of two frequency bands. It does that with one of two
machine learning methods, a support vector machine (SVM) or a Gaussian mixture model (GMM). A fuzzy controller, a set of if-then rules, then
turns the DBS frequency up or down.

**State: built, parts only.** Nothing here closes the loop, so nothing has been compared with the paper yet and there are no scores. We worked
from the paper and its supplement alone, and this is how far we got.

## What's here

All of it is in `parts.py`.

| Part | From | What you can use it for |
| --- | --- | --- |
| `RULES_SVM`, `RULES_GMM`: the 99 and 72 rules, from the state and how fast it changes to a step in frequency | Tables 1 and 2 | a fuzzy controller of your own, once you choose its fuzzy sets |
| `premise_certainty`: how much each rule applies | "Inference Mechanism" | the same |
| `BANDS_HZ`: the 16 bands the two are picked from, over 2 s windows that overlap by half | "Feature Extraction" | reading the same bands from any circuit's signal |
| `in_target`: whether a state is in the range the controller aims for | "Latency" | timing how long a controller takes to get there |
| `band_gain`: how stimulation changes the signal in one band, in a straight line from 0 to 90 Hz | "Modulating Network", "Stimulation Parameters" | a simple stand-in for the effect of DBS, once you choose how large it is |
| `mcc`, `wce`: two scores for a yes-or-no detector | Eqs. 5 and 6 | scoring anything that says "parkinsonian" or "not", on any circuit |
| `nop`: how many operations a method costs | Eq. 7 | comparing how cheap controllers are to run |

## What's missing

| We didn't find | What it's needed for |
| --- | --- |
| the brain signals of the nine patients, or the models that make the test signals. The paper says its data are available on request | the simulated patient |
| how large the effect of stimulation is in each band, the kind of filter, and what happens above 90 Hz | the simulated patient |
| the trained values of the SVM and the GMM, and how each gives a number from 0 to 1 | the controller's input |
| most of the fuzzy sets as numbers. The text gives their shapes (triangles for the SVM, Gaussians for the GMM), their full ranges and the target sets, and Figs. 7 and 8 draw the rest | the controller. We don't use a value read off a plot until a person has checked it |
| how the rules are combined into one frequency, beyond the minimum, "ANDing" and the center of gravity | the controller |
| how often the frequency is updated, and where it starts | the loop |

**Next:** with the fuzzy sets read off the figures by a person, and our own choices for the rest, the SVM version of the controller could run on
a circuit here. It would be our version of it, and we'd say so.

## Our choices

- **"-0" and "0"** are both in the rule tables. We haven't found how they differ, so we keep them as text.
- **`band_gain` refuses** anything outside 0 to 90 Hz, and has no default size.
- **`mcc` and `wce` raise an error** when they're undefined.

Tests: `tests/test_mohammed2020.py`. They check the code, not the paper's results.
