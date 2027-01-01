#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# onoff_own_effect.py, all three runs in one job: tuning, the choice with its cost check, the two scored runs. No scoring
# here. PYTHON: the twin's interpreter. The same command from the same commit goes on after a stop (exit 75).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
PYTHON=${PYTHON:-$HERE/../.venv/bin/python}
OUT=${OUT:-$ROOT/runs/onoff-own-effect}
# a memory pool that grows on demand slows big batches badly under WSL2 (twin/README.md)
export XLA_PYTHON_CLIENT_PREALLOCATE=true
"$PYTHON" -I "$HERE/onoff_own_effect.py" tune --out "$OUT"
"$PYTHON" -I "$HERE/onoff_own_effect.py" choose --out "$OUT"
"$PYTHON" -I "$HERE/onoff_own_effect.py" first --out "$OUT"
exec "$PYTHON" -I "$HERE/onoff_own_effect.py" second --out "$OUT"
