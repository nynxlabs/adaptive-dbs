#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# The clinical rules while beta comes in bursts, on the twin (clinical_bursts.py), as one job.
#   smoke: the widest batch, 1.2 s, straight through and again with a stop (SIGTERM) and a restart: every saved
#          array must be the same, and the full run must fit its GPU-hours
#   full:  calibration, the rules, their matched rivals. Only after a smoke run at the same commit. No scoring here
#   all:   both, one after the other
# PYTHON: the twin's interpreter. The same command goes on after a stop (exit 75).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../../.." && pwd)
PYTHON=${PYTHON:-$HERE/../.venv/bin/python}; OUT=${OUT:-$ROOT/runs/clinical-bursts}
[ -e "$ROOT/extras/fleming2020/.upstream" ] || { echo "run python3 extras/fleming2020/fetch.py first"; exit 2; }
# a memory pool that grows on demand slows big batches badly under WSL2 (twin/README.md)
export XLA_PYTHON_CLIENT_PREALLOCATE=true
study() { local step=$1 out=$2; shift 2; "$PYTHON" -I "$HERE/clinical_bursts.py" "$step" --root "$ROOT" --out "$out" "$@"; }
# a time limit sends TERM to this script too: wait for the step to save, then leave with its code
trap 'echo "asked to stop: the step saves first"' TERM
smoke() {
  local S=$OUT/smoke pid code=0
  if [ -e "$S/smoke-check.json" ]; then echo "smoke: done already"; return; fi
  rm -rf "$S"; mkdir -p "$S"      # an interrupted smoke run starts over: it's minutes, and `whole` must be unbroken
  study smoke "$S/whole"
  "$PYTHON" -I "$HERE/clinical_bursts.py" smoke --root "$ROOT" --out "$S/stopped" > "$S/stopped.log" 2>&1 & pid=$!
  until grep -q '^t = 0.5 s' "$S/stopped.log"; do kill -0 $pid; sleep 0.2; done
  kill -TERM $pid; wait $pid || code=$?
  cat "$S/stopped.log"; [ $code = 75 ] || { echo "expected exit 75, got $code"; exit 1; }
  study smoke "$S/stopped"
  study smoke-check "$S"
}
full() {
  local step
  for step in calibrate ladder refine rules match; do
    [ -e "$OUT/full/$step.json" ] || study "$step" "$OUT/full" --needs-smoke "$OUT/smoke/smoke-check.json"
  done
}
case "${1:-}" in
  smoke) smoke ;;
  full) full ;;
  all) smoke; full ;;
  *) echo "usage: $0 smoke|full|all"; exit 2 ;;
esac
