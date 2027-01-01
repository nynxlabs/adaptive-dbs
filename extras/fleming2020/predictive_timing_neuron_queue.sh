#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# The eight runs of predictive_timing_neuron.py, WIDTH at a time (default: 1). Judges nothing.
# Finished runs are kept and a stopped one goes on from its last checkpoint: the same command resumes.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-$PWD/runs/predictive-timing-neuron}
mkdir -p "$OUT/logs"
one() {
  local rc=0
  uv run --quiet python -u -m extras.fleming2020.predictive_timing_neuron run --out "$OUT" --pattern "$1" --seed "$2" >> "$OUT/logs/$1-s$2.log" 2>&1 || rc=$?
  echo "$(date -Is) $1 seed $2: exit $rc, $(tail -n 1 "$OUT/logs/$1-s$2.log" | cut -c1-200)"
  return $rc
}
export -f one; export OUT
printf '%s\n' "off 0" "off 1" "on_time 0" "blind 0" "on_time 1" "blind 1" "constant 0" "constant 1" |
  xargs -P "${WIDTH:-1}" -L 1 bash -c 'one "$@"' _
echo "$(date -Is) all eight runs finished" | tee "$OUT/finished"
