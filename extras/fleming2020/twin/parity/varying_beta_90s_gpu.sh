#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# The varying-beta study's dual LIF runs again, to 90 s (the same 12 seeds, studies/varying_beta.py), one GPU job
# from a committed tree. Rerun the same command to resume:
#   (in our job queue: GPU, low priority) bash twin/parity/varying_beta_90s_gpu.sh <root checkout> <out dir>
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."   # extras/fleming2020
. twin/parity/limit.sh
ROOT=${1:?root checkout}; OUT=${2:?out dir}
case "$OUT" in /*) ;; *) echo "out dir must be absolute"; exit 2 ;; esac
if [ -n "$(git status --porcelain --untracked-files=no -- twin)" ] || \
   [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=all -- adapters controllers)" ]; then
  echo "uncommitted twin code or adapters/controllers; commit first"; exit 2
fi
mkdir -p "$OUT"; LOG=$OUT/run.log
echo "$(date -Is) varying-beta 90 s, twin $(git rev-parse --short HEAD)"
if [ -n "${SCRUFF_PROGRESS:-}" ]; then  # simulated seconds done of 90, from the run's own log
  ( while sleep 60; do t=$(grep -o '^t = [0-9]*' "$LOG" 2>/dev/null | tail -1 | grep -o '[0-9]*'); echo "${t:-0}/90" > "$SCRUFF_PROGRESS"; done ) &
  trap "kill $! 2>/dev/null" EXIT
fi
limit 12h twin/.venv/bin/python -I twin/studies/varying_beta.py run --root "$ROOT" --out "$OUT" --seed-start 210 --seeds 12 \
  --copies step:dual_lif --duration-s 90 >> "$LOG" 2>&1
rc=$?; echo "$(date -Is) 90 s rc=$rc"; (( rc )) && tail -5 "$LOG"; exit $rc
