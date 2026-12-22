"""Run our controllers on your own plant.

    uv run python examples/your_plant.py

`TheirSimulator` stands in for your simulator: its own clock (ms), its own units, no idea about this
repository. `YourPlant` is the wrapper you write: it says what the simulator accepts and records,
and turns our commands into its calls. Everything else (pairing, seeds, metrics, result files) is
the same as for our plants. The simulator here is made up and models nothing.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from adapters import (
    Adapter,
    IncompatiblePairError,
    Observation,
    PlantCapabilities,
    PulseClock,
    SignalNeed,
    SignalSpec,
    StepResult,
    StimCommand,
    StimCommandError,
    StimLimits,
    StimState,
    whole_steps,
)
from adapters.results import from_traces, result, save
from controllers.parkinsons.baselines import ContinuousDBS, DualThreshold, NoStim, SingleThreshold, calibrate

FREQUENCY_HZ, WIDTH_MS = 130.0, 0.06  # this simulator's stimulator has a fixed rate and pulse


class TheirSimulator:
    """Stands in for yours: a noisy level that stimulation current (uA) pushes down."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.level = 40.0

    def advance_ms(self, n_ms: int, current_ua: float) -> np.ndarray:
        """One LFP band-power sample per ms, in uV^2."""
        target = 40.0 / (1.0 + current_ua / 100.0)
        out = np.empty(n_ms)
        for i in range(n_ms):
            self.level += (target - self.level) / 150.0 + 0.5 * self.rng.standard_normal()
            out[i] = abs(self.level)
        return out


class YourPlant:
    """The wrapper: `capabilities`, `reset(seed)` and `step(duration_s, command)`."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.capabilities = PlantCapabilities(
            # a range for what a controller may set; None (or on_off=False) for what it may not
            stim=StimLimits(amplitude=(0.0, 300.0), amplitude_units="uA", on_off=True),
            signals=(SignalSpec("lfp_power", "uV^2", 1000.0),),
            min_step_s=0.001,
            initial_stim=StimState(FREQUENCY_HZ, 200.0, WIDTH_MS, on=False),
        )
        self.clock = PulseClock()  # pulse times from the rate; report your own if you have them

    def reset(self, seed: int | None = None) -> Observation:
        self.seed = self.seed if seed is None else seed
        self.sim, self.stim, self.ms = TheirSimulator(self.seed), self.capabilities.initial_stim, 0
        self.clock.reset()
        return self._observation(0, np.zeros(0))  # nothing recorded yet

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        n_ms = whole_steps(duration_s, self.capabilities.min_step_s)
        if n_ms is None:
            raise ValueError(f"{duration_s} s is not a whole number of ms")
        if problems := self.capabilities.stim.problems(command):
            raise StimCommandError("; ".join(problems))
        self.stim, start = self.stim.apply(command), self.ms
        samples = self.sim.advance_ms(n_ms, self.stim.amplitude if self.stim.delivering else 0.0)
        self.ms += n_ms
        pulses = self.clock.pulses(start / 1000.0, self.ms / 1000.0, self.stim)
        return StepResult(self._observation(start, samples), pulses, self.stim)

    def _observation(self, start_ms: int, samples: np.ndarray) -> Observation:
        spec = self.capabilities.signals[0]
        return Observation(start_ms / 1000.0, self.ms / 1000.0, {spec.name: samples}, {spec.name: spec})


CALIBRATED_ON = "a no-stimulation run on the scored seed"
SIGNAL = SignalNeed("lfp_power", "uV^2")
PERIOD_S, DURATION_S, SEEDS = 0.02, 4.0, range(5)


def refused() -> str:
    """This simulator's rate is fixed, so a controller that sets frequency doesn't fit it."""
    try:
        Adapter(ContinuousDBS(FREQUENCY_HZ, control_period_s=PERIOD_S), YourPlant())
    except IncompatiblePairError as e:
        return str(e)
    raise AssertionError("expected a refusal")


def run() -> dict[str, dict]:
    controllers = {
        "single_threshold": ({"name": "SingleThreshold", "config": {"threshold_percentile": 50.0, "calibrated_on": CALIBRATED_ON}},
                             lambda cal: SingleThreshold.calibrated(cal, SIGNAL)),
        "dual_threshold": ({"name": "DualThreshold", "config": {"mode": "on_off", "threshold_percentiles": [25.0, 75.0],
                                                               "calibrated_on": CALIBRATED_ON}},
                           lambda cal: DualThreshold.calibrated(cal, SIGNAL, mode="on_off")),
    }
    traces: dict[str, list] = {name: [] for name in controllers}
    references = []
    for seed in SEEDS:
        plant = YourPlant(seed)
        cal = calibrate(plant, SIGNAL, seed=seed, duration_s=DURATION_S, control_period_s=PERIOD_S)
        references.append(Adapter(NoStim(PERIOD_S), plant).run(DURATION_S, seed))
        for name, (_, make) in controllers.items():
            traces[name].append(Adapter(make(cal), plant).run(DURATION_S, seed))
    return {name: result(f"{info['name']} on YourPlant", controller=info,
                         plant={"name": "YourPlant", "version": "1.0", "config": {}},
                         protocol={"duration_s": DURATION_S, "control_period_s": PERIOD_S},
                         precision="float64", seeds=SEEDS,
                         metrics=from_traces(traces[name], SIGNAL.name, references))
            for name, (info, _) in controllers.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Our controllers on your plant.")
    ap.add_argument("--out", type=Path, default=Path("runs/examples"))
    args = ap.parse_args()
    print("A pair that doesn't fit is refused, with the reason:\n" + refused() + "\n")
    for name, r in run().items():
        s = r["metrics"]["suppression"]["values"]
        print(f"{r['label']}: mean suppression {sum(s) / len(s):.2f} over {len(s)} seeds ->",
              save(r, args.out / f"your_plant_{name}.json"))


if __name__ == "__main__":
    main()
