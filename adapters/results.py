"""Result files anyone can write, and one command that compares two of them (docs/compare.md).

    uv run python -m adapters.results compare A.json B.json [--paired]
    uv run python -m adapters.results check FILE.json

A result file is plain JSON: one controller on one plant, scored over some seeds. Each metric
holds one value per seed, or only a mean, a standard deviation and the number of runs, so
numbers from a paper's table or from a private simulator fit too. Nothing about how a result was
made has to be shared to compare it.

`compare` reports B - A for every metric both files have, with a 95 % confidence interval over
seeds, and lists every setting that differs between the files. It never says two results are the
same: an interval that includes 0 only means these runs don't show a difference.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from .metrics import RunMetrics, summarize
from .pairing import Trace

FORMAT = "adaptive-dbs-results/1"
FORMATS = (FORMAT, "rl-adaptive-dbs-results/1")  # the second is from before the project was renamed; still read
LEVEL = 0.95
CONTEXT = ("controller", "plant", "protocol", "code", "precision", "seeds")

# Our metrics (adapters/metrics.py): units and definition. {s} = the signal's name, {su} = its
# units, {a} = the plant's amplitude units.
STANDARD: dict[str, tuple[str, str]] = {
    "biomarker_mean": ("{su}", "mean of all samples of {s} over the scored run"),
    "suppression": ("1", "1 - mean({s}) / mean({s}) without stimulation, same plant and seed"),
    "time_on_fraction": ("1", "share of the scored run with stimulation on and frequency, amplitude and width above 0"),
    "mean_frequency_hz": ("Hz", "time-weighted mean frequency while stimulation is on"),
    "mean_amplitude": ("{a}", "time-weighted mean amplitude while stimulation is on"),
    "mean_pulse_width_ms": ("ms", "time-weighted mean pulse width while stimulation is on"),
    "pulse_rate_hz": ("1/s", "delivered pulses / length of the scored run"),
    "energy_per_s": ("({a})^2*ms/s", "sum of amplitude^2 * pulse width over delivered pulses / length of the scored run"),
}


class ResultError(ValueError):
    """A result file that doesn't follow the format; the message lists every problem."""


# ---------------------------------------------------------------- making a result


def standard_metric(name: str, values: Sequence[float], *, signal: str, signal_units: str,
                    amplitude_units: str) -> dict:
    """One of our metrics (`STANDARD`), one value per seed. NaN (undefined) becomes null."""
    units, definition = STANDARD[name]
    fill = {"s": signal, "su": signal_units, "a": amplitude_units}
    return {"units": units.format(**fill), "definition": definition.format(**fill),
            "values": [float(v) if math.isfinite(v) else None for v in values]}


def from_traces(traces: Sequence[Trace], signal: str, references: Sequence[Trace] | None = None) -> dict:
    """Every standard metric for `traces` (one per seed); `references` are the no-stimulation runs
    on the same plant and seeds, in the same order (without them there's no suppression)."""
    if references is not None and [t.seed for t in references] != [t.seed for t in traces]:
        raise ValueError("references must have the same seeds as traces, in the same order")
    rows = [summarize(t, signal, r) for t, r in zip(traces, references or [None] * len(traces))]
    caps = traces[0].capabilities
    names = [n for n in RunMetrics.__dataclass_fields__ if references is not None or n != "suppression"]
    return {n: standard_metric(n, [getattr(r, n) for r in rows], signal=signal,
                               signal_units=caps.signal(signal).units,
                               amplitude_units=caps.stim.amplitude_units) for n in names}


def result(label: str, *, controller: Mapping, plant: Mapping, protocol: Mapping, precision: str,
           metrics: Mapping[str, Mapping], seeds: Sequence[int] | None = None,
           code: Mapping | None = None) -> dict:
    """A checked result. `code` defaults to this package's version and commit."""
    out = {"format": FORMAT, "label": label, "controller": dict(controller), "plant": dict(plant),
           "protocol": dict(protocol), "code": dict(code) if code is not None else this_code(),
           "precision": precision, "metrics": {k: dict(v) for k, v in metrics.items()}}
    if seeds is not None:
        out["seeds"] = [int(s) for s in seeds]
    out = json.loads(json.dumps(out, default=_plain))  # tuples, NumPy numbers and enums as JSON has them
    _raise(out, label)
    return out


def this_code() -> dict:
    """This package's version, its commit when it runs from a git checkout, and what it ran on."""
    here = Path(__file__).resolve()

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(here.parent), *args], capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    # only if this file is tracked: an installed copy may sit inside someone else's repository
    ours = git("ls-files", "--error-unmatch", here.name) is not None
    try:
        version = metadata.version("adaptive-dbs")
    except metadata.PackageNotFoundError:
        version = "unknown"
    return {"name": "adaptive-dbs", "version": version, "commit": git("rev-parse", "HEAD") if ours else None,
            "modified": bool(git("status", "--porcelain", "--untracked-files=no")) if ours else None,
            "python": platform.python_version(), "numpy": np.__version__}


def save(res: Mapping, path: str | Path) -> Path:
    _raise(res, str(path))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def load(path: str | Path) -> dict:
    def not_json(token: str):
        raise ResultError(f"{path}: {token} isn't JSON; write null for an undefined value")

    try:
        res = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=not_json)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ResultError(f"{path}: not a JSON file ({e})") from e
    _raise(res, str(path))
    return res


def _plain(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"{type(x).__name__} isn't JSON; describe it with plain values")


# ---------------------------------------------------------------- checking


def _number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _count(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 1


def problems(res: Any) -> list[str]:
    """Every way `res` breaks the format (empty if it's fine)."""
    if not isinstance(res, Mapping):
        return ["the file must hold one JSON object"]
    out = []
    if res.get("format") not in FORMATS:
        out.append(f"format must be {FORMAT!r}, not {res.get('format')!r}")
    for key in ("label", "precision"):
        if not isinstance(res.get(key), str) or not res[key]:
            out.append(f"{key} must be text ('unknown' if you don't know it)")
    for key, need in (("controller", "name"), ("plant", "name"), ("code", "name"), ("protocol", None)):
        block = res.get(key)
        if not isinstance(block, Mapping):
            out.append(f"{key} must be an object")
        elif need and not isinstance(block.get(need), str):
            out.append(f"{key}.{need} must be text")
    if isinstance(res.get("protocol"), Mapping) and not _number(res["protocol"].get("duration_s")):
        out.append("protocol.duration_s must be a number (seconds scored per run)")
    seeds = res.get("seeds")
    if seeds is not None and not (isinstance(seeds, list) and seeds and len({repr(s) for s in seeds}) == len(seeds)
                                  and all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)):
        out.append("seeds must be a list of different whole numbers")
        seeds = None
    metrics = res.get("metrics")
    if not isinstance(metrics, Mapping) or not metrics:
        return out + ["metrics must be an object with at least one metric"]
    for name, m in metrics.items():
        if not isinstance(m, Mapping):
            out.append(f"metrics.{name} must be an object")
            continue
        for key in ("units", "definition"):
            if not isinstance(m.get(key), str) or not m[key]:
                out.append(f"metrics.{name}.{key} must be text (units '1' for a plain ratio)")
        if "values" in m:
            v = m["values"]
            if any(k in m for k in ("mean", "sd", "n")):
                out.append(f"metrics.{name}: give values, or mean, sd and n, not both")
            if not isinstance(v, list) or not v or not all(x is None or _number(x) for x in v):
                out.append(f"metrics.{name}.values must be a list of numbers (null where undefined)")
            elif seeds is None:
                out.append(f"metrics.{name}.values needs a valid `seeds` list, one seed per value")
            elif len(v) != len(seeds):
                out.append(f"metrics.{name} has {len(v)} values for {len(seeds)} seeds")
        else:
            n, sd = m.get("n"), m.get("sd")
            if not _number(m.get("mean")) or not _count(n):
                out.append(f"metrics.{name} needs values, or mean, sd and n (whole number of runs)")
            elif not (_number(sd) and sd >= 0 or sd is None and n == 1):
                out.append(f"metrics.{name}.sd must be a number >= 0 (null only when n is 1)")
    return out


def _raise(res: Any, where: str) -> None:
    if bad := problems(res):
        raise ResultError(f"{where}: not a valid result:\n" + "\n".join(f"  - {p}" for p in bad))


# ---------------------------------------------------------------- comparing


def _stats(m: Mapping) -> tuple[int, float, float | None]:
    """(n, mean, sample sd); sd is None for one run. Rounding-level spread counts as none."""
    if "values" not in m:
        return m["n"], float(m["mean"]), None if m["n"] == 1 else float(m["sd"])
    v = np.asarray(m["values"], dtype=float)
    mean = float(v.mean())
    if v.size == 1:
        return 1, mean, None
    sd = float(v.std(ddof=1))
    return v.size, mean, 0.0 if sd <= 1e-12 * float(np.abs(v).max()) else sd


def _interval(delta: float, se: float, df: float) -> list[float]:
    h = float(stats.t.ppf(0.5 + LEVEL / 2, df)) * se
    return [delta - h, delta + h]


def welch(a: tuple, b: tuple) -> list[float] | None:
    """The 95 % interval for mean(b) - mean(a) from (n, mean, sd) of independent runs (Welch)."""
    (na, ma, sa), (nb, mb, sb) = a, b
    if sa is None or sb is None or sa == sb == 0:
        return None
    va, vb = sa ** 2 / na, sb ** 2 / nb
    return _interval(mb - ma, math.sqrt(va + vb), (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1)))


def _flat(x: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(x, Mapping) and x:
        return {k: v for key, sub in x.items() for k, v in _flat(sub, f"{prefix}.{key}" if prefix else str(key)).items()}
    return {prefix: x}


def _differences(key: str, a: Any, b: Any) -> list[dict]:
    """The settings of one block that differ; only the names when the two are different things."""
    if key in ("controller", "plant", "code") and a["name"] != b["name"]:
        return [{"setting": key, "a": a["name"], "b": b["name"]}]
    fa, fb = _flat(a, key), _flat(b, key)
    return [{"setting": k, "a": fa.get(k), "b": fb.get(k)} for k in dict.fromkeys([*fa, *fb]) if fa.get(k) != fb.get(k)]


def _pairing_problems(a: Mapping, b: Mapping) -> list[str]:
    out = []
    if not a.get("seeds") or set(a["seeds"]) != set(b.get("seeds") or ()):
        out.append("both files need the same seeds")
    if a["plant"] != b["plant"]:
        out.append("both files need the same plant and plant config: a seed only means the same run there")
    return out


def compare(a: Mapping, b: Mapping, *, paired: bool = False) -> dict:
    """B - A for every metric, and every setting that differs. See the module docstring."""
    if paired and (bad := _pairing_problems(a, b)):
        raise ResultError("can't pair by seed: " + "; ".join(bad))
    settings = [d for key in CONTEXT for d in _differences(key, a.get(key), b.get(key))]
    rows = {}
    for name in dict.fromkeys([*a["metrics"], *b["metrics"]]):
        ma, mb = a["metrics"].get(name), b["metrics"].get(name)
        rows[name] = _row(ma, mb, a, b, paired)
    return {"a": a["label"], "b": b["label"], "paired": paired, "level": LEVEL,
            "settings": settings, "metrics": rows}


def _row(ma: Mapping | None, mb: Mapping | None, a: Mapping, b: Mapping, paired: bool) -> dict:
    if ma is None or mb is None:
        return {"skipped": f"only in {'B' if ma is None else 'A'}"}
    if ma["units"] != mb["units"]:
        return {"skipped": f"units differ: {ma['units']} in A, {mb['units']} in B"}
    for side, m in (("A", ma), ("B", mb)):
        if gaps := sum(v is None for v in m.get("values", ())):
            return {"skipped": f"undefined for {gaps} of {len(m['values'])} seeds in {side}"}
    if paired and not ("values" in ma and "values" in mb):
        return {"skipped": "pairing by seed needs one value per seed in both files"}
    sa, sb = _stats(ma), _stats(mb)
    delta = sb[1] - sa[1]
    if paired:
        at = dict(zip(b["seeds"], mb["values"]))
        d = [at[s] - v for s, v in zip(a["seeds"], ma["values"])]
        n, delta, sd = _stats({"values": d})
        if sd is not None and sd <= 1e-12 * max(abs(v) for v in (*ma["values"], *mb["values"])):
            sd = 0.0
        ci = _interval(delta, sd / math.sqrt(n), n - 1) if sd else None
        lone = n == 1
    else:
        ci, lone = welch(sa, sb), sa[2] is None or sb[2] is None
    if abs(delta) <= 1e-12 * max(abs(sa[1]), abs(sb[1])):
        delta = 0.0  # rounding, not a difference
    if ci is None:
        reading = "one run on a side: no interval" if lone else "no spread: no interval"
    elif ci[0] <= 0 <= ci[1]:
        reading = "no clear difference"
    else:
        reading = "B higher" if delta > 0 else "B lower"
    row = {"units": ma["units"], "a": dict(zip(("n", "mean", "sd"), sa)), "b": dict(zip(("n", "mean", "sd"), sb)),
           "delta": delta, "ci": ci, "relative": delta / abs(sa[1]) if sa[1] else None, "reading": reading}
    if ma["definition"] != mb["definition"]:
        row["definitions"] = {"a": ma["definition"], "b": mb["definition"]}
    return row


def report(c: Mapping) -> str:
    """The comparison as text."""
    def num(x: float | None) -> str:
        return "-" if x is None else f"{x:.4g}"

    how = "paired by seed" if c["paired"] else "independent runs, Welch"
    lines = [f"A: {c['a']}", f"B: {c['b']}", "", f"B - A, 95 % interval over seeds ({how})", ""]
    table = [("metric", "units", "A mean (sd, n)", "B mean (sd, n)", "B - A", "95 % interval", "change", "reading")]
    skipped, notes = [], []
    for name, r in c["metrics"].items():
        if "skipped" in r:
            skipped.append(f"  {name}: {r['skipped']}")
            continue
        side = [f"{num(s['mean'])} ({num(s['sd'])}, {s['n']})" for s in (r["a"], r["b"])]
        ci = f"[{num(r['ci'][0])}, {num(r['ci'][1])}]" if r["ci"] else "-"
        rel = "-" if r["relative"] is None else f"{100 * r['relative']:+.1f} %"
        mark = "*" if "definitions" in r else ""
        table.append((name + mark, r["units"], *side, num(r["delta"]), ci, rel, r["reading"]))
        if mark:
            notes += [f"  {name}", f"    A: {r['definitions']['a']}", f"    B: {r['definitions']['b']}"]
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    lines += ["  ".join(x.ljust(w) for x, w in zip(row, widths)).rstrip() for row in table]
    if notes:
        lines += ["", "* defined differently in the two files, so the difference may only be the definition:", *notes]
    if skipped:
        lines += ["", "Not compared:", *skipped]
    if any(s["setting"] == "plant" for s in c["settings"]):
        lines += ["", "The plants differ, so this compares two whole setups, not two controllers."]
    if c["settings"]:
        lines += ["", "Settings that differ (any of them may explain a difference):"]
        lines += [f"  {s['setting']}: {json.dumps(s['a'])} -> {json.dumps(s['b'])}" for s in c["settings"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adapters.results", description="Check and compare result files (docs/compare.md).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compare", help="report B - A for every metric both files have")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--paired", action="store_true",
                   help="match runs by seed: only when both files ran the same plant, config and seeds")
    p.add_argument("--json", metavar="FILE", help="also write the comparison as JSON")
    p = sub.add_parser("check", help="say whether a file follows the format")
    p.add_argument("file")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "check":
            load(args.file)
            print(f"{args.file}: ok")
            return 0
        c = compare(load(args.a), load(args.b), paired=args.paired)
        print(report(c))
        if args.json:
            Path(args.json).write_text(json.dumps(c, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return 0
    except (ResultError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
