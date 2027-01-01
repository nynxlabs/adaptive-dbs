"""The varying-beta NEURON check's rule and protocol (no model run)."""
import numpy as np

from adapters.scenarios import varying_beta as vb
from extras.fleming2020 import varying_beta_neuron as vn


def test_every_number_is_counted():
    n = 0
    for task in vn.TASKS:
        k = int(round(vn.protocol(task)[3].duration_s / vb.PERIOD_S))
        n += len(vn.numbers(task, np.ones(k), np.ones(k)))
    assert n == vn.N_JUDGED - 3        # three are a controller's that isn't here yet


def test_false_alarms_and_real_gaps():
    rng = np.random.default_rng(0)
    names = {"a": 12, "b": 16}

    def draw(shift, n):
        return [{str(i): 10 + shift + rng.normal() for i in range(vn.N_JUDGED // 2)} for _ in range(n)]

    def rate(shift):
        return np.mean([vn.judge({t: draw(shift, 2) for t in names}, {t: draw(0, n) for t, n in names.items()})["verdict"]
                        == "disagrees" for _ in range(400)])
    assert rate(0.0) < 0.09
    assert rate(5.0) > 0.95
