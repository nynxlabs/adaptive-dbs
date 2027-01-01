#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# Stop and go on, on the real twin: a short clinical-rules step straight through, and the same one stopped by
# SIGTERM partway and started again. Every saved array must be the same. Seeds 910-911, 20 ms steady state:
# wiring only. PYTHON: the twin's interpreter; OUT: a scratch folder.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../../.." && pwd)
PYTHON=${PYTHON:-$HERE/../.venv/bin/python}; OUT=${OUT:-$ROOT/runs/clinical-resume}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
rm -rf "$OUT/whole" "$OUT/stopped" "$OUT/result.txt"; mkdir -p "$OUT"
cmd() { exec "$PYTHON" -I "$HERE/../studies/clinical_rules.py" constant --root "$ROOT" --out "$OUT/$1" --amp-mA 1.5 \
  --seed-start 910 --seeds 2 --duration-s 1 --ss-ms 20 --dtype "${DTYPE:-f32}"; }
( cmd whole )
( cmd stopped ) > "$OUT/stopped.log" 2>&1 & pid=$!
until grep -q '^t = 0.5 s' "$OUT/stopped.log"; do kill -0 $pid; sleep 0.2; done
kill -TERM $pid; code=0; wait $pid || code=$?
cat "$OUT/stopped.log"; [ $code = 75 ] || { echo "expected exit 75, got $code"; exit 1; }
[ ! -e "$OUT/stopped/constant.json" ]
( cmd stopped )
"$PYTHON" -I - "$OUT" <<'PY'
import json, sys
import numpy as np
out = sys.argv[1]
a, b = (np.load(f"{out}/{d}/constant.npz") for d in ("whole", "stopped"))
assert json.load(open(f"{out}/stopped/constant.json"))["resumed"] and sorted(a.files) == sorted(b.files)
same = {k: bool(np.array_equal(a[k], b[k])) for k in a.files}
text = ("PASS" if all(same.values()) else "FAIL") + ": " + json.dumps(same) + "\n"
open(f"{out}/result.txt", "w").write(text)
print(text)
sys.exit(not all(same.values()))
PY
