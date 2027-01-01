"""Parts of the spike-timing Parkinson's detector of Siddique, Zhang & An (2023), Front Comput
Neurosci 17:1274575 (CC BY 4.0). Not a detector you can train: README.md lists what we didn't find.
Spike times are in ms, as in section 3.1. licenses.yaml: `controller.siddique2023`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Fig. 5, input side first: (kind, units). The last layer is also a softmax.
LAYERS: dict[str, tuple[tuple[str, int], ...]] = {
    "8-layer S-LSTM": (("lstm", 512), ("dense", 2048), ("dense", 4096), ("dense", 4096),
                       ("dense", 2048), ("dense", 1024), ("dense", 512), ("dense", 137)),
    "7-layer S-LSTM": (("lstm", 512), ("dense", 4096), ("dense", 4096), ("dense", 2048),
                       ("dense", 1024), ("dense", 512), ("dense", 137)),
    "7-layer SNN": (("dense", 2048), ("dense", 4096), ("dense", 4096), ("dense", 2048),
                    ("dense", 1024), ("dense", 512), ("dense", 137)),
}

TRAINING = {"optimizer": "adadelta", "learning_rate": 0.05, "epochs": 100}  # section 3.2
N_SAMPLES = 30_000  # section 3.2
SPLITS = {"60-40": 0.60, "75-25": 0.75, "90-10": 0.90}  # training share, section 3.2
NOISE_MS = {"moderate": (7.0, 4.0), "moderate to high": (15.0, 12.0),
            "very high": (30.0, 25.0)}  # (mean, standard deviation), section 3.3; ms is our reading


def bounded_relu(x, alpha: float):
    """Eq. 2 with its condition |beta - 0.5| = |alpha - 0.5|, so beta = 1 - alpha.

    alpha = 0 is the bounded ReLU; alpha = 0.5 is the step function (1 from x = 0.5 up). You choose how
    alpha moves between them during training.
    """
    if not 0.0 <= alpha <= 0.5:
        raise ValueError("alpha must be in [0, 0.5]")
    x = np.asarray(x, dtype=float)
    if alpha == 0.5:
        return (x >= 0.5).astype(float)
    return np.clip((x - alpha) / (1.0 - 2.0 * alpha), 0.0, 1.0)


def add_timing_noise(times_ms, mean_ms: float, sd_ms: float, rng: np.random.Generator):
    """Algorithm 1, Eq. 3-4: add a Gaussian draw to every non-zero spike time; zeros stay zero.

    We don't clip or re-sort the result, so times can go negative, pass the end of the window or change
    order. Returns a new array.
    """
    times = np.array(times_ms, dtype=float)
    spikes = times != 0
    times[spikes] += rng.normal(mean_ms, sd_ms, size=int(spikes.sum()))
    return times


def split_sizes(split: str, n: int = N_SAMPLES) -> tuple[int, int]:
    """(training, validation) sample counts, section 3.2."""
    n_train = round(n * SPLITS[split])
    return n_train, n - n_train


@dataclass(frozen=True)
class Confusion:
    """Counts with PD as the positive class, and Table 1's measures except the AUC score."""

    tn: int
    fp: int
    fn: int
    tp: int

    def measures(self) -> dict[str, float]:
        """The standard definitions.

        Undefined (ZeroDivisionError) if a class is empty or never predicted.
        """
        tn, fp, fn, tp = (int(n) for n in (self.tn, self.fp, self.fn, self.tp))  # NumPy integers overflow, and divide by zero quietly
        acc = (tp + tn) / (tn + fp + fn + tp)
        precision, recall = tp / (tp + fp), tp / (tp + fn)
        specificity = tn / (tn + fp)
        mcc = (tp * tn - fp * fn) / ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
        return {"ACC": acc, "MCR": 1 - acc, "Precision": precision, "Recall": recall,
                "Specificity": specificity, "FPR": 1 - specificity, "FNR": 1 - recall,
                "F1": 2 * tp / (2 * tp + fp + fn), "MCC": mcc}
