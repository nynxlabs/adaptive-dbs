"""Shared bits of the parity scripts: output folder, run metadata, JSON."""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "runs" / "k16_parity"  # gitignored (runs/)


def meta() -> dict[str, Any]:
    """What produced a result: commit, versions, devices, time."""
    def git(*a):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            return None
    out = {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "plants")),
           "python": platform.python_version(), "numpy": np.__version__, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    try:
        import jax
        out["jax"] = jax.__version__
        out["jax_devices"] = [str(d) for d in jax.devices()]
    except Exception as e:  # noqa: BLE001
        out["jax"] = f"unavailable: {e}"
    return out


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


def save(name: str, result: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(_clean(result), indent=1))
    return path
