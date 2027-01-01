#!/usr/bin/env bash
# Siddique et al. 2026's comparison on the twin (studies/siddique2026.py), one GPU job from a committed tree:
#   (in our job queue: GPU, low priority) bash twin/parity/siddique_gpu.sh <root checkout> <out dir> \
#       <saved Biswas runs with the same seeds> [first seed] [seeds]
# A 0.4 s smoke run (seed 0) comes first; the 30 s batch starts only if its constant-drive off and
# open-loop copies equal the saved Biswas copies exactly. Rerun the same command to resume.
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
. twin/parity/limit.sh
ROOT=${1:?root checkout}; OUT=${2:?out dir}; BISWAS=${3:?saved Biswas runs}; FIRST=${4:-0}; SEEDS=${5:-4}
case "$OUT" in /*) ;; *) echo "out dir must be absolute"; exit 2 ;; esac
if [ -n "$(git status --porcelain --untracked-files=no -- twin)" ] || \
   [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=all -- adapters controllers)" ]; then
  echo "uncommitted twin code or adapters/controllers; commit first"; exit 2
fi
mkdir -p "$OUT"
S="twin/.venv/bin/python -I twin/studies/siddique2026.py"
SMOKE="$OUT/smoke-$(git rev-parse --short HEAD)"   # one per commit, so changed code can't pass on an old smoke run
echo "$(date -Is) siddique2026, twin $(git rev-parse --short HEAD), seeds $FIRST+$SEEDS"
limit 1h $S run --root "$ROOT" --out "$SMOKE" --seeds 1 --duration-s 0.4 > "$OUT/smoke.log" 2>&1 \
  || { rc=$?; echo "smoke run failed rc=$rc"; tail -5 "$OUT/smoke.log"; exit $rc; }
timeout 300 $S check --root "$ROOT" --out "$SMOKE" --biswas "$BISWAS" || { echo "smoke check failed"; exit 1; }
limit 6h $S run --root "$ROOT" --out "$OUT/ds" --seed-start "$FIRST" --seeds "$SEEDS" > "$OUT/ds.seeds$FIRST.log" 2>&1
rc=$?; echo "$(date -Is) batch rc=$rc"; (( rc )) && { tail -5 "$OUT/ds.seeds$FIRST.log"; exit $rc; }
timeout 300 $S check --root "$ROOT" --out "$OUT/ds" --biswas "$BISWAS"; rc=$?
timeout 300 $S summary --root "$ROOT" --out "$OUT/ds" > "$OUT/summary.txt" 2>&1
echo "$(date -Is) checked rc=$rc"
exit $rc
