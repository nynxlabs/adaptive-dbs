#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# predictive_timing.py: `smoke` = a 0.4 s test run on seeds that are never scored, stopped once and resumed;
# `full` = the 10 scored seeds, 30 s, only once the test run has passed at the same commit. No scoring here.
# PYTHON: the twin's interpreter. The same `full` command goes on after a stop.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
PYTHON=${PYTHON:-$HERE/../.venv/bin/python}
OUT=${OUT:-$ROOT/runs/predictive-timing}
# a memory pool that grows on demand slows big batches badly under WSL2 (twin/README.md)
export XLA_PYTHON_CLIENT_PREALLOCATE=true
study() { "$PYTHON" -I "$HERE/predictive_timing.py" "$@"; }
case "${1:-}" in
  smoke)
    short=(--out "$OUT/smoke" --seed-start 900 --duration-s 0.4)
    rc=0; study run "${short[@]}" --leave-after 10 || rc=$?
    [ "$rc" = 75 ] || { echo "the test run should have stopped after 10 calls (exit 75), got $rc"; exit 1; }
    study run "${short[@]}"
    study smoke-check "${short[@]}" ;;
  full) exec "$PYTHON" -I "$HERE/predictive_timing.py" run --out "$OUT/full" --needs-smoke "$OUT/smoke/smoke.json" ;;
  *) echo "usage: $0 smoke|full"; exit 2 ;;
esac
