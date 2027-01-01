"""Wave-free starting networks for other papers on the Popovych & Tass 2019 plant.

The rule (ours), the saved spin-ups (state and STN spikes) and the search are `popovych2019_panels`' own; this
file only names the coupling. A paper gets one search per coupling it calls synchronized, once, before any scored run.
Lists are found by file name in plants/parkinsons/popovych2019/, so each paper's has its own name:

    python -m adapters.wave_free plants.parkinsons.popovych2017:SYNCHRONIZED OUT.json --cache runs/popovych2017-cache \
        --first 401 --tries 24 --need 3 --spinup-s 300 --min-silence-ms 30
"""
from __future__ import annotations

import argparse
import importlib
from dataclasses import fields
from pathlib import Path

import numpy as np

from adapters import popovych2019_panels as base
from plants.parkinsons.popovych2019 import NetworkParams

CODE = ("adapters/wave_free.py", "adapters/popovych2019_panels.py")


def overrides(network: NetworkParams) -> dict:
    """The fields in which `network` differs from the 2019 one: how that runner names a network."""
    default = NetworkParams()
    return {f.name: getattr(network, f.name) for f in fields(network) if getattr(network, f.name) != getattr(default, f.name)}


def spun_up(network: NetworkParams, seed: int, spinup_s: float, folder: str | Path) -> dict[str, np.ndarray]:
    """The network after its spin-up, computed once and kept in `folder`: its state `y`, `f`, and the
    spin-up's STN spikes `t` (ms, up to 0) and `c`. The search saves the same files the runs start from."""
    base._use_cache_dir(str(folder))
    return base._spun_up({"network": overrides(network) or None, "network_seed": seed, "spinup_s": spinup_s, "condition": {}})


def network_seeds(config: dict, coupling: str, network: NetworkParams, seed: int) -> list[int]:
    """The networks a panel uses at one coupling: the chosen wave-free ones if the config's `networks_files`
    names a file for it, else seed, seed + 1, ... (a coupling the paper doesn't call synchronized)."""
    name = (config.get("networks_files") or {}).get(coupling)
    keys = {k: config[k] for k in ("networks", "spinup_s", "min_silence_ms")}
    return base.network_seeds({**keys, "networks_file": name, "network": overrides(network) or None}, seed)


def wave_share(onsets: list[np.ndarray], a_s: float, b_s: float) -> float:
    """Share of a window's whole seconds with a wave round the ring, where every cell has a phase."""
    from plants.parkinsons.popovych2019.analysis import ring_turns

    w = ring_turns(onsets, np.arange(np.ceil(a_s), b_s) * 1000.0)
    w = w[~np.isnan(w)]
    return float((w != 0).mean()) if len(w) else float("nan")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Choose a coupling's wave-free networks (once, before any scored run).")
    p.add_argument("network", help="module:NAME of a NetworkParams")
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--tries", type=int, required=True)
    p.add_argument("--need", type=int, required=True)
    p.add_argument("--spinup-s", type=float, required=True)
    p.add_argument("--min-silence-ms", type=float, required=True)
    a = p.parse_args(argv)
    module, name = a.network.split(":")
    base._use_cache_dir(str(a.cache.resolve()))
    ok = base.select_networks(a.out, a.first, a.tries, a.need, a.spinup_s, a.min_silence_ms,
                              overrides(getattr(importlib.import_module(module), name)) or None)
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
