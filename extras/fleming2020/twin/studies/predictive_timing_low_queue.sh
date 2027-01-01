#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# predictive_timing_low.py, both runs in one job: the screen, the choice with its cost check, the final run. No scoring
# here. PYTHON: the twin's interpreter. The same command from the same commit goes on after a stop (exit 75).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
PYTHON=${PYTHON:-$HERE/../.venv/bin/python}
OUT=${OUT:-$ROOT/runs/predictive-timing-low}
# a memory pool that grows on demand slows big batches badly under WSL2 (twin/README.md)
export XLA_PYTHON_CLIENT_PREALLOCATE=true
"$PYTHON" -I "$HERE/predictive_timing_low.py" screen --out "$OUT"
"$PYTHON" -I "$HERE/predictive_timing_low.py" choose --out "$OUT"
exec "$PYTHON" -I "$HERE/predictive_timing_low.py" final --out "$OUT"
