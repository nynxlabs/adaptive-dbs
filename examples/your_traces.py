"""Score your own recordings with our metrics, sharing no code with us.

    uv run python examples/your_traces.py                 # makes and scores demo traces
    uv run python examples/your_traces.py FOLDER ...      # scores yours (see --help)

FOLDER holds plain CSV files, one set per seed (or per run), each with a header line:

    signal_<seed>.csv     time_s, value                      the biomarker, evenly sampled
    pulses_<seed>.csv     time_s, amplitude, pulse_width_ms  one line per delivered pulse
    reference_<seed>.csv  time_s, value                      the same run without stimulation (optional)

Only have a table of means? Skip this and write the result file by hand: examples/results/my_numbers.json
is a template.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from adapters import Pulses
from adapters.metrics import energy_per_s, suppression
from adapters.results import result, save, standard_metric


def read(path: Path, columns: int) -> np.ndarray:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
    if not lines:  # a header and nothing else: no pulses were delivered
        return np.zeros((0, columns))
    rows = np.loadtxt(lines, delimiter=",", ndmin=2)
    if rows.shape[1] != columns:
        raise SystemExit(f"{path}: expected {columns} columns, found {rows.shape[1]}")
    return rows


def signal_mean(path: Path, duration_s: float) -> float:
    """The mean of an evenly sampled trace, once its times agree with `duration_s`."""
    t, values = read(path, 2).T
    if t.size < 2:
        raise SystemExit(f"{path}: needs at least two samples")
    span = np.ptp(t) * t.size / (t.size - 1)  # n even samples cover n intervals
    if abs(span - duration_s) > 0.01 * duration_s:
        raise SystemExit(f"{path}: its samples cover {span:.4g} s, not {duration_s:g} s (time_s in seconds? right --duration-s?)")
    return float(values.mean())


def score(folder: Path, *, controller: str, plant: str, code: str, precision: str, duration_s: float,
          signal: str, signal_units: str, amplitude_units: str) -> dict:
    names = sorted((p.stem.removeprefix("signal_") for p in folder.glob("signal_*.csv")))
    if not names or not all(n.isdecimal() for n in names):
        raise SystemExit(f"{folder}: needs signal_<seed>.csv files, <seed> a whole number")
    with_reference = [(folder / f"reference_{s}.csv").exists() for s in names]
    if any(with_reference) and not all(with_reference):
        raise SystemExit(f"{folder}: some seeds have a reference_<seed>.csv and some don't")
    rows: dict[str, list[float]] = {"biomarker_mean": [], "pulse_rate_hz": [], "energy_per_s": []}
    if all(with_reference):
        rows["suppression"] = []
    for s in names:
        mean = signal_mean(folder / f"signal_{s}.csv", duration_s)
        pulses = Pulses(*read(folder / f"pulses_{s}.csv", 3).T)
        if len(pulses) and np.ptp(pulses.times_s) > duration_s:
            raise SystemExit(f"{folder}: pulses_{s}.csv spans more than {duration_s} s")
        rows["biomarker_mean"].append(mean)
        rows["pulse_rate_hz"].append(len(pulses) / duration_s)
        rows["energy_per_s"].append(energy_per_s(pulses, duration_s))
        if "suppression" in rows:
            rows["suppression"].append(suppression(mean, signal_mean(folder / f"reference_{s}.csv", duration_s)))
    units = dict(signal=signal, signal_units=signal_units, amplitude_units=amplitude_units)
    return result(f"{controller} on {plant}", controller={"name": controller}, plant={"name": plant},
                  protocol={"duration_s": duration_s}, code={"name": code}, precision=precision, seeds=[int(s) for s in names],
                  metrics={name: standard_metric(name, v, **units) for name, v in rows.items()})


def demo(folder: Path, duration_s: float = 5.0) -> None:
    """Made-up traces, so the example runs as it is."""
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(1, round(duration_s * 100) + 1) / 100.0
    times = np.arange(0.0, duration_s, 1.0 / 100.0)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        for name, level in (("signal", 0.6), ("reference", 1.0)):
            values = level + 0.05 * rng.standard_normal() + 0.1 * rng.standard_normal(t.size)
            np.savetxt(folder / f"{name}_{seed}.csv", np.column_stack([t, values]), delimiter=",",
                       header="time_s,value", comments="")
        np.savetxt(folder / f"pulses_{seed}.csv", np.column_stack([times, np.full_like(times, 2.0), np.full_like(times, 0.06)]),
                   delimiter=",", header="time_s,amplitude,pulse_width_ms", comments="")


def main() -> None:
    ap = argparse.ArgumentParser(description="Turn CSV traces into a result file.")
    ap.add_argument("folder", type=Path, nargs="?", help="your CSV files (none: made-up demo traces)")
    ap.add_argument("--controller", default="my controller")
    ap.add_argument("--plant", default="my plant")
    ap.add_argument("--code", default="my code", help="the name and version of what made the traces")
    ap.add_argument("--precision", default="unknown", help="float64, float32, ...")
    ap.add_argument("--signal", default="beta_power", help="the biomarker's name")
    # needed for your own traces: a wrong guess here would give wrong numbers
    ap.add_argument("--duration-s", type=float, help="length of each trace")
    ap.add_argument("--signal-units")
    ap.add_argument("--amplitude-units")
    ap.add_argument("--out", type=Path, default=Path("runs/examples/my_traces.json"))
    args = vars(ap.parse_args())
    out, folder = args.pop("out"), args.pop("folder")
    needed = {"duration_s": 5.0, "signal_units": "a.u.", "amplitude_units": "mA (toy)"}  # the demo's
    if folder is None:
        args.update(needed)
        folder = out.parent / "demo_traces"
        demo(folder, args["duration_s"])
    elif missing := [k for k in needed if args[k] is None]:
        ap.error("your own traces need " + ", ".join("--" + k.replace("_", "-") for k in missing))
    print("wrote", save(score(folder, **args), out))


if __name__ == "__main__":
    main()
