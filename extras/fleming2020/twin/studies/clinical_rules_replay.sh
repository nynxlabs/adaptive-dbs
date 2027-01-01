#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# After clinical_rules_queue.sh: each main rule's saved amplitudes played back on the next seed, then the
# comparison. PYTHON: the twin's interpreter. FIRST: the first run's folder, only read.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
PYTHON=${PYTHON:-$HERE/../.venv/bin/python}
FIRST=${FIRST:-$ROOT/runs/clinical-rules/twin}
OUT=${OUT:-$ROOT/runs/clinical-rules-replay}
export XLA_PYTHON_CLIENT_PREALLOCATE=true
run() { "$PYTHON" -I "$HERE/clinical_rules.py" "$1" --root "$ROOT" --out "$OUT" --first "$FIRST" "${@:2}"; }
[ -e "$OUT/replay.json" ] || run replay --duration-s 45
run replay-compare
