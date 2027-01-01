# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""pawtrace panel entry: the controller comparison of Biswas & An 2024 (arXiv 2407.17756), DBS
off, open-loop 2.5 mA, on-off LIF and dual LIF, 30 s each, on the Fleming 2020 circuit.

Panels: the biswas2024 paper's ``onoff-lif`` and ``dual-lif`` panels in our private pawtrace
project, ``run.entry: extras.fleming2020.biswas2024_panel:comparison``.

Thin glue: the scenario, the controllers and the measures are the core's
(``adapters.scenarios.biswas2024``, written from the paper only); this module hands the core
runner a factory for our ``FlemingPlant`` (the self-tuning entry's, with a 30 s run length and
its own model folders). It runs in the core environment and imports the core, never the reverse.
"""
from __future__ import annotations

from pathlib import Path

from extras.fleming2020.plant import STEADY_STATES
from extras.fleming2020.selftuning_panel import PLANT_DEFAULTS, _panel_config, plant_factory_for

PLANT = {**PLANT_DEFAULTS, "max_duration_s": 30.0,
         "work_root": str(STEADY_STATES.parent / "biswas2024" / "model")}


def comparison(config: dict, seed: int, fresh: bool = False) -> dict:
    """Run (or reuse) every controller of the config through the core runner; return its series.
    A stopped run resumes from its newest checkpoint unless ``fresh``."""
    config = dict(config or {})
    plant_settings = {**PLANT, **(config.pop("plant", None) or {})}
    from adapters.scenarios.biswas2024 import run_comparison

    return run_comparison(config, int(seed), plant_factory=plant_factory_for(seed, plant_settings), fresh=fresh)


# The settings behind the scores in controllers/parkinsons/biswas2024/README.md, for use without a panel
# file: the core's defaults, this circuit's ARV scale, and the dual controller falling either way.
SETTINGS = {"signal_units": "mV", "to_uV": 1000, "controllers": ["onoff_lif", "dual_lif", "dual_lif_reset"],
            "variants": {"dual_lif_reset": {"base": "dual_lif", "decrease": "reset"}}, "run_missing": True}
TABLE = ("mse_pct_rectified", "mse_pct_signed", "power_pct_pulse", "se_printed_uW_pulse", "se_suppression_uW_pulse")


def table(config: dict, seeds: list[int]) -> dict:
    """{measure: {controller: (mean, sd)}} over the saved runs of ``seeds``; a missing run is an error."""
    import numpy as np

    from adapters.scenarios.biswas2024 import labels_of, measures, run_one

    labels, per_seed, plants = labels_of(config), [], []
    for s in seeds:
        runs = {lab: run_one(lab, config, s, None, load_only=True) for lab in labels}
        missing = [lab for lab, r in runs.items() if r is None or not r.complete]
        if missing:
            raise SystemExit(f"seed {s}: no finished run of {', '.join(missing)}")
        plants += [r.plant.get("identity") for r in runs.values()]
        per_seed.append(measures(runs))
    if any(p != plants[0] for p in plants):
        raise SystemExit("these runs come from different versions of the circuit, so they don't belong in one table")
    return {m: {lab: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
                for lab in labels for v in [[ms[lab][m] for ms in per_seed]]} for m in TABLE}


def _seeds(text: str) -> list[int]:
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main(argv: list[str] | None = None) -> int:
    """Run (or reuse) ONE controller, so the runs can go side by side in separate processes, or print the
    table of the saved runs (``--table 0-9``)."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--panel", type=Path, help="a panel yaml (default: the settings behind our published scores)")
    ap.add_argument("--config", default="paper_only")
    ap.add_argument("--seed", type=int, default=0)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--only", metavar="LABEL", help="run one controller, e.g. off, open_loop, onoff_lif")
    what.add_argument("--table", metavar="SEEDS", type=_seeds, help="print mean and sd over saved runs, e.g. 0-9")
    ap.add_argument("--fresh", action="store_true",
                    help="start over: delete the run's checkpoints and progress file (default: resume from the newest checkpoint)")
    args = ap.parse_args(argv)
    config = dict(SETTINGS) if args.panel is None else _panel_config(args.panel, args.config)
    plant_settings = {**PLANT, **(config.pop("plant", None) or {})}
    from adapters.scenarios.biswas2024 import checkpoint_store, labels_of, run_one

    if args.table is not None:
        for m, row in table(config, args.table).items():
            print(f"{m:24s}", "  ".join(f"{lab} {a:.2f} ({sd:.2f})" for lab, (a, sd) in row.items()))
        return 0
    if args.only not in labels_of(config):
        raise SystemExit(f"{args.only} is not a controller of config {args.config!r}: {labels_of(config)}")
    factory = plant_factory_for(args.seed, plant_settings)
    run_one(args.only, config, args.seed, factory, checkpoints=checkpoint_store(config, factory, fresh=args.fresh),
            fresh=args.fresh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
