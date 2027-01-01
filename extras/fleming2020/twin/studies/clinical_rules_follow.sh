#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# After clinical_rules_queue.sh: a 1.37 mA constant (the dual threshold's own RMS amplitude) on the same
# seeds, then the comparison. PYTHON: the twin's interpreter. The first run's folder is only read.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
PYTHON=${PYTHON:-$HERE/../.venv/bin/python}
FIRST=${FIRST:-$ROOT/runs/clinical-rules/twin}
OUT=${OUT:-$ROOT/runs/clinical-rules-follow/const-1.37}
export XLA_PYTHON_CLIENT_PREALLOCATE=true
run() { "$PYTHON" -I "$HERE/clinical_rules.py" "$1" --root "$ROOT" --out "$OUT" --amp-mA 1.37 "${@:2}"; }
[ -e "$OUT/constant.json" ] || run constant --seed-start 420 --seeds 16 --duration-s 45
run compare --first "$FIRST" --rules dual dual_high
