#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# The clinical rules on the twin: calibrate, find Little's threshold in two passes, run
# the comparison in two halves of 8 seeds, summarise.
# PYTHON: the twin's interpreter; OUT: the results folder. A finished step is skipped, so the same
# command goes on after a stop.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
PYTHON=${PYTHON:-$HERE/../.venv/bin/python}
OUT=${OUT:-$ROOT/runs/clinical-rules/twin}
if [ ! -e "$ROOT/extras/fleming2020/.upstream" ]; then
  echo "the circuit's files are missing: run python3 extras/fleming2020/fetch.py first"; exit 2
fi
# a memory pool that grows on demand slows big batches badly under WSL2 (twin/README.md)
export XLA_PYTHON_CLIENT_PREALLOCATE=true
step() {   # step <file it leaves> <runner arguments>
  if [ -e "$OUT/$1.json" ]; then echo "$1: done already"; return; fi
  shift
  "$PYTHON" -I "$HERE/clinical_rules.py" "$@" --root "$ROOT" --out "$OUT"
}
step calibrate calibrate --seed-start 400 --seeds 8 --duration-s 12
step ladder ladder --seed-start 400 --seeds 8 --duration-s 12
step refine refine --seed-start 400 --seeds 8 --duration-s 12
step run-420-427 run --seed-start 420 --seeds 8 --duration-s 45
step run-428-435 run --seed-start 428 --seeds 8 --duration-s 45
step summary summary --seed-start 420 --seeds 16
