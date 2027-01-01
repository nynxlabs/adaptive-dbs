#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# The varying-beta experiment (our own study; studies/varying-beta.md) on the twin, one stage per GPU job, from a
# committed tree. Rerun the same command to resume.
#   (in our job queue: GPU, low priority) bash twin/parity/varying_beta_gpu.sh step <root> <out dir> <saved Biswas runs>
#   ... varying_beta_gpu.sh rest <root> <out dir> <saved Biswas runs> <NEURON verdict.json>
# ``rest`` refuses unless the NEURON check agreed.
# A 0.4 s smoke run on seed 0 comes first: its fixed 0.245 nA copies must equal the saved ones exactly.
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
. twin/parity/limit.sh
STAGE=${1:?step or rest}; ROOT=${2:?root checkout}; OUT=${3:?out dir}; SAVED=${4:?saved Biswas runs}
case "$OUT" in /*) ;; *) echo "out dir must be absolute"; exit 2 ;; esac
if [ -n "$(git status --porcelain --untracked-files=no -- twin)" ] || \
   [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=all -- adapters controllers)" ]; then
  echo "uncommitted twin code or adapters/controllers; commit first"; exit 2
fi
if [ "$STAGE" = rest ]; then
  grep -q '^ "verdict": "agrees"' "${5:?the NEURON verdict.json}" || { echo "the NEURON check didn't agree: nothing more runs"; exit 3; }
fi
mkdir -p "$OUT"
S="twin/.venv/bin/python -I twin/studies/varying_beta.py"
echo "$(date -Is) varying-beta $STAGE, twin $(git rev-parse --short HEAD)"
limit 1h $S run --root "$ROOT" --out "$OUT/smoke-$STAGE" --seed-start 0 --seeds 1 --duration-s 0.4 \
  --copies high:off,open_loop,onoff_lif,dual_lif step:off drift:off > "$OUT/smoke-$STAGE.log" 2>&1 \
  || { rc=$?; echo "smoke run failed rc=$rc"; tail -5 "$OUT/smoke-$STAGE.log"; exit $rc; }
timeout 300 $S check --root "$ROOT" --out "$OUT/smoke-$STAGE" --saved "$SAVED" || { echo "smoke check failed"; exit 1; }
batch() {  # name, first seed, seeds, copies...
  local name=$1 first=$2 n=$3; shift 3
  limit 8h $S run --root "$ROOT" --out "$OUT/$name" --seed-start "$first" --seeds "$n" --copies "$@" >> "$OUT/$name.log" 2>&1
  local rc=$?; echo "$(date -Is) $name rc=$rc"; (( rc )) && { tail -5 "$OUT/$name.log"; exit $rc; }; return 0
}
case "$STAGE" in
  step) batch step 210 12 step:off,open_loop,onoff_lif,dual_lif,dual_lif_slow,self_tuning ;;
  rest)
    batch rest 210 6 "high:off,onoff_lif,dual_lif,dual_lif_slow,self_tuning" "drift:off,onoff_lif,dual_lif,self_tuning" \
      "low:off,self_tuning" "mid:off,self_tuning" ;;
  *) echo "step or rest"; exit 2 ;;
esac
echo "$(date -Is) $STAGE finished"
