#!/usr/bin/env bash
# One of the last two gap tests (studies/README.md § Gap tests): the P law, or no 3 mA limit. From a committed
# checkout:
#   bash twin/studies/variants_gpu.sh <p_law|limit> <this checkout> <absolute twin/runs dir>
# Seeds 0-15, scored against the 16-seed sweep's control (gaptests_queue.sh, run first). Checkpoints every
# 30 min: the same command resumes a stopped run and skips a finished one.
set -u
cd "$(dirname "$0")/../.."
TEST=${1:?p_law or limit}; ROOT=${2:?checkout with controllers/ and adapters/}; RUNS=${3:?absolute twin/runs dir}
S=$PWD/twin/studies; PY=$PWD/twin/.venv/bin/python; VARIANTS=$S/${TEST}_variants.json; OUT=$RUNS/$TEST
[[ $TEST == p_law || $TEST == limit ]] || { echo "the test is p_law or limit"; exit 2; }
[[ $RUNS == /* ]] || { echo "the runs dir must be absolute"; exit 2; }
[[ -z $(git -C "$ROOT" status --porcelain -- adapters controllers extras/fleming2020/twin) ]] || { echo "uncommitted code; commit first"; exit 2; }
mkdir -p "$OUT"
"$PY" -I "$S/selftuning.py" run --root "$ROOT" --out "$OUT/table2" --seed-start 0 --seeds 16 --dtype f64+cableds \
  --variants "$VARIANTS" --reading "$TEST" >> "$OUT/table2.log" 2>&1 || exit
"$PY" -I "$S/gaptests.py" reruns --root "$ROOT" --first "$RUNS/table2-f64/table2" --unseal "$RUNS/verdict-c/f64.json" \
  --out "$OUT/table2" --control "$RUNS/table2-ds-gapsweep/reruns" --variants "$VARIANTS" \
  --json "$OUT/table2.json" > "$OUT/table2.txt" 2>&1
