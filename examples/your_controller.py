"""Plug in your own controller and compare it with ours.

    uv run python examples/your_controller.py                          # toy plant, seconds
    uv run python examples/your_controller.py --plant kumaravelu2016   # a real circuit, minutes

Replace `HoldOn` with your controller. It needs three things: `needs` (what it reads and sets, and
how often it acts), `reset(seed)` and `act(observation)`. The adapter refuses a plant that can't
give it what it needs, and says why.

The toy plant (plants/mock) models nothing: use it to get your code running, never for a finding.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from adapters import Adapter, ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam, Trace
from adapters.results import compare, from_traces, report, result, save
from controllers.parkinsons.baselines import ContinuousDBS, NoStim, SingleThreshold, calibrate


class HoldOn:
    """Yours: turn on when the biomarker crosses a threshold, and stay on for at least `hold_s`."""

    def __init__(self, biomarker: SignalNeed, threshold: float, hold_s: float, control_period_s: float):
        self.biomarker, self.threshold = biomarker, threshold
        self.hold_periods = round(hold_s / control_period_s)
        self.needs = ControllerNeeds(signals=(biomarker,), stim_params=frozenset({StimParam.ON}),
                                     control_period_s=control_period_s)
        self.left = 0

    def reset(self, seed: int) -> None:
        self.left = 0

    def act(self, observation: Observation) -> StimCommand:
        level = observation.mean(self.biomarker.name)  # None if there was no sample
        if level is not None and level > self.threshold:
            self.left = self.hold_periods
        on = self.left > 0
        self.left = max(self.left - 1, 0)
        return StimCommand(on=on)


def mock():
    from plants.mock import MockConfig, MockPlant
    return dict(make=lambda seed: MockPlant(MockConfig(), seed), biomarker=SignalNeed("beta_power", "a.u."),
                info={"name": "MockPlant", "config": asdict(MockConfig())},
                period_s=0.01, discard_s=0.0, duration_s=5.0, seeds=range(8))


def kumaravelu2016():
    from plants.parkinsons.kumaravelu2016.controlled import SIGNAL, UNITS, ControlledPlant
    from plants.parkinsons.kumaravelu2016.params import make_config
    config = {"state": "pd"}
    # each biomarker sample covers the last 1 s, so the first second of a run still holds activity
    # from before the controller started: run it, but don't score it
    return dict(make=lambda seed: ControlledPlant(config, seed), biomarker=SignalNeed(SIGNAL, UNITS),
                info={"name": "kumaravelu2016.ControlledPlant", "config": make_config(config)},
                period_s=0.1, discard_s=1.0, duration_s=5.0, seeds=range(4))


PLANTS = {"mock": mock, "kumaravelu2016": kumaravelu2016}
PERCENTILE, HOLD_S = 50.0, 0.3
# both threshold rules take their level from the same place, and the result file says where
THRESHOLD = {"threshold_percentile": PERCENTILE, "calibrated_on": "a no-stimulation run on the scored seed"}


def run_scored(controller, plant, setup: dict, seed: int) -> Trace:
    """One run, without its first `discard_s`."""
    trace = Adapter(controller, plant).run(setup["discard_s"] + setup["duration_s"], seed)
    return replace(trace, records=trace.records[round(setup["discard_s"] / setup["period_s"]):])


def run(setup: dict) -> dict[str, dict]:
    """Your controller and two of ours on the same plant and seeds: {name: result}."""
    bio, period, duration = setup["biomarker"], setup["period_s"], setup["duration_s"]
    controllers = {
        "hold_on": ({"name": "HoldOn", "config": {**THRESHOLD, "hold_s": HOLD_S}},
                    lambda cal: HoldOn(bio, cal.percentile(PERCENTILE), HOLD_S, period)),
        "single_threshold": ({"name": "SingleThreshold", "config": THRESHOLD},
                             lambda cal: SingleThreshold.calibrated(cal, bio, percentile=PERCENTILE)),
        "continuous": ({"name": "ContinuousDBS", "config": {"frequency_hz": 130.0}},
                       lambda cal: ContinuousDBS(130.0, control_period_s=period)),
    }
    traces: dict[str, list] = {name: [] for name in controllers}
    references = []
    for seed in setup["seeds"]:
        plant = setup["make"](seed)
        cal = calibrate(plant, bio, seed=seed, duration_s=duration, control_period_s=period)
        references.append(run_scored(NoStim(period), plant, setup, seed))
        for name, (_, make) in controllers.items():
            traces[name].append(run_scored(make(cal), plant, setup, seed))
    return {name: result(f"{info['name']} on {setup['info']['name']}", controller=info, plant=setup["info"],
                         protocol={"duration_s": duration, "discard_s": setup["discard_s"], "control_period_s": period},
                         precision="float64", seeds=setup["seeds"],
                         metrics=from_traces(traces[name], bio.name, references))
            for name, (info, _) in controllers.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Your controller against ours, on the same plant and seeds.")
    ap.add_argument("--plant", choices=PLANTS, default="mock")
    ap.add_argument("--out", type=Path, default=Path("runs/examples"))
    args = ap.parse_args()
    results = run(PLANTS[args.plant]())
    paths = {name: save(r, args.out / f"{args.plant}_{name}.json") for name, r in results.items()}
    # same plant and seeds, so the runs can be paired by seed
    print(report(compare(results["single_threshold"], results["hold_on"], paired=True)))
    print("\nResult files:", *paths.values(), sep="\n  ")


if __name__ == "__main__":
    main()
